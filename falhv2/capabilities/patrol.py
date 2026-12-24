"""Plan a station tour and refresh each requested snapshot through L4 navigation."""

from __future__ import annotations

from collections import defaultdict
import fcntl
from functools import lru_cache
import math
import sys
import time

from falhv2.paths import runtime_root
from falhv2.robot_adapter.client import RobotAdapterClient


def _order(nodes, start, end, cost):
    """Minimum path from start, with an optional fixed finish. Bound DP memory."""
    nodes = tuple(nodes)
    if len(nodes) > 12:
        remaining = set(nodes)
        result = []
        cur = start
        while remaining:
            cur = min(remaining, key=lambda j: (cost(cur, j), j))
            remaining.remove(cur)
            result.append(cur)
        return result

    @lru_cache(maxsize=None)
    def solve(cur, mask):
        if not mask:
            return (0.0 if end is None else cost(cur, end)), ()
        best = (math.inf, ())
        for i, nxt in enumerate(nodes):
            if mask & (1 << i):
                dist, path = solve(nxt, mask ^ (1 << i))
                candidate = (cost(cur, nxt) + dist, (nxt,) + path)
                best = min(best, candidate)
        return best

    try:
        return list(solve(start, (1 << len(nodes)) - 1)[1])
    finally:
        solve.cache_clear()


def plan_route(views, pose, grid=None, spec=None, return_home=False):
    """Order stations and headings. Only the navigation backend decides feasibility.

    Legacy callers may still pass grid and spec. Neither is used for scheduling.
    """
    origin = -1  # Station indices in anchor plans are zero-based.
    positions = {origin: (pose["x"], pose["y"])}
    groups = defaultdict(dict)
    for v in views:
        s = v["station_index"]
        xy = tuple(v["position"])
        if len(xy) != 2 or not all(math.isfinite(n) for n in (*xy, v["yaw_rad"])):
            raise ValueError(f"Invalid anchor pose at station {s}")
        if positions.setdefault(s, xy) != xy:
            raise ValueError(f"Inconsistent positions at station {s}")
        groups[s][v["yaw_index"]] = v["yaw_rad"]

    def distance(i, j):
        return math.dist(positions[i], positions[j])

    order = _order(groups, origin, origin if return_home else None, distance)
    route = []
    prev, heading = origin, pose["yaw_rad"]
    for i, s in enumerate(order):
        x, y = positions[s]
        px, py = positions[prev]
        if (x, y) != (px, py):
            heading = math.atan2(y - py, x - px)
        angles = groups[s]
        exit_angle = None
        if i + 1 < len(order) or return_home:
            tx, ty = positions[order[i + 1] if i + 1 < len(order) else origin]
            if (tx, ty) != (x, y):
                exit_angle = math.atan2(ty - y, tx - x)
        targets = {**angles, -1: heading, -2: exit_angle}
        yaws = _order(angles, -1, -2 if exit_angle is not None else None,
                      lambda a, b: abs(math.remainder(targets[b] - targets[a], math.tau)))
        route.append({"station_index": s, "position": [x, y], "yaw_indices": yaws,
                      "leg_m": round(distance(prev, s), 3)})
        prev, heading = s, angles[yaws[-1]]
    home_m = distance(prev, origin) if return_home else 0.0
    return {"route": route, "unreachable": [], "reachability_check": "on_navigation",
            "distance_metric": "euclidean",
            "solver": "held_karp" if len(order) <= 12 else "nearest_neighbor",
            "return_leg_m": round(home_m, 3),
            "estimated_distance_m": round(sum(s["leg_m"] for s in route) + home_m, 3)}


def _check_writer(reg):
    """A live map-daemon holds an exclusive flock on this particular map."""
    path = reg.db_path.with_name(reg.db_path.name + ".writer.lock")
    if path.is_file():
        with path.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return
    raise ConnectionError("No map-daemon for this map. Check bash falhv2.sh status and FALHV2_SESSION.")


def patrol_anchors(reg, *, pending=False, dry_run=False, return_home=False, timeout_s=None,
                   retry_aborted=True, on_progress=None):
    """Do not dispatch another goal until navigation and capture both succeed."""
    t0 = time.monotonic()
    report = {"status": "error", "dry_run": dry_run, "mode": "pending" if pending else "all",
              "return_home": return_home, "retry_aborted": retry_aborted, "refreshed": 0, "visits": []}
    db = reg.snapshots
    client = reg.robot_client
    patrol_lock = None

    def check_map():
        if token != db.anchor_plan_change_token():
            raise ValueError("Anchor plan changed. Preview the new route before continuing.")
        grid = client.get_occupancy_grid()
        if not grid or not grid.get("map_id") or not grid.get("content_sha256"):
            raise ConnectionError("Live grid or map identity unavailable")
        db.validate_active_plan(live_map_id=grid["map_id"], live_grid_sha256=grid["content_sha256"])
        if not dry_run and isinstance(client, RobotAdapterClient):
            _check_writer(reg)

    def navigate_goal(attempts, **target):
        # A timeout can leave a goal active. Only retry an explicitly aborted goal.
        for attempt in range(2 if retry_aborted else 1):
            if attempt:
                print("  Navigation aborted. Retrying the same goal once in 1 s.", file=sys.stderr, flush=True)
                time.sleep(1.0)
                check_map()
            if on_progress is not None:
                on_progress(dict(planned_views=count, refreshed=report["refreshed"], attempt=attempt + 1,
                                 station_index=target.get("station_index"), yaw_index=target.get("yaw_index"),
                                 returning_home="station_index" not in target))
            result = reg.navigate_to(timeout_s=timeout_s, **target)
            attempts.append({k: result[k] for k in ("status", "elapsed_s", "error", "xy_error_m", "yaw_error_deg")
                             if k in result})
            if result.get("status") != "aborted":
                break
        return result

    try:
        if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("--timeout-s must be positive and finite")
        if reg.replaying:
            raise ValueError("Anchor patrol requires a live session")
        if not dry_run:
            # CLI and HTTP share one chassis, even across named map sessions.
            path = runtime_root() / ".run" / "patrol-anchors.lock"
            path.parent.mkdir(parents=True, exist_ok=True)
            patrol_lock = path.open("a+b")
            try:
                fcntl.flock(patrol_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                report.update(status="busy", error="Another anchor patrol is running")
                return report
        token = db.anchor_plan_change_token()
        views = reg.list_anchors()["views"]
        if not views:
            raise ValueError("No anchor views. Check FALHV2_SESSION or run falhv2 plan-anchors.")
        report.update(plan_revision=views[0]["plan_revision"], total_views=len(views))
        if pending:
            views = [v for v in views if v["status"] in ("unvisited", "stale")]
        report["requested"] = len(views)
        if not views:
            report.update(status="nothing_pending", route=[], planned_views=0, unreachable=[], estimated_distance_m=0)
            return report
        if isinstance(client, RobotAdapterClient):
            try:
                health = client.health(timeout_s=1.0)
            except TimeoutError:
                health = {}
            if not health.get("grid_ready") or not health.get("rgbd_ready"):
                if dry_run:
                    report["offline_views"] = [[v["station_index"], v["yaw_index"]] for v in views]
                raise ConnectionError("L2 grid/RGB-D not ready. Check bash robot.sh status. No route without live pose.")
        check_map()
        pose = reg.get_robot_pose()
        if not all(math.isfinite(pose[k]) for k in ("x", "y", "yaw_rad")):
            raise ValueError("Cannot patrol with an invalid robot pose")
        report["start_pose"] = {k: pose[k] for k in ("x", "y", "yaw_rad")}
        report.update(plan_route(views, pose, return_home=return_home))
        route = report["route"]
        count = sum(len(stop["yaw_indices"]) for stop in route)
        # Keep reachable_views as a compatibility alias for the scheduled count.
        report.update(planned_views=count, reachable_views=count, station_count=len(route))
        if count != len(views):
            raise ValueError("Incomplete patrol schedule. Check anchor positions and view indices.")
        if dry_run:
            report["status"] = "dry_run"
            return report
        print(f"Patrol: {count} views, {len(route)} stations, "
              f"{report['estimated_distance_m']:.2f} m straight-line estimate", file=sys.stderr)
        for stop in route:
            s = stop["station_index"]
            for y in stop["yaw_indices"]:
                check_map()
                print(f"[{report['refreshed']+1}/{count}] station={s} yaw={y}", file=sys.stderr, flush=True)
                visit = {"station_index": s, "yaw_index": y, "attempts": []}
                report["visits"].append(visit)
                res = navigate_goal(visit["attempts"], station_index=s, yaw_index=y, wait_for_snapshot=True)
                visit.update(nav_status=res.get("status"), snapshot_refreshed=bool(res.get("snapshot_refreshed")))
                if res.get("status") != "succeeded" or not visit["snapshot_refreshed"]:
                    visit["details"] = {k: res[k] for k in ("error", "xy_error_m", "yaw_error_deg") if k in res}
                    report.update(status="navigation_failed" if res.get("status") != "succeeded"
                                  else "snapshot_not_refreshed", failed_view=visit)
                    return report
                if token != db.anchor_plan_change_token():
                    raise ValueError("Anchor plan changed during navigation")
                report["refreshed"] += 1
                print(f"  snapshot refreshed ({report['refreshed']}/{count})", file=sys.stderr, flush=True)
        if return_home:
            check_map()
            print("Returning to start pose", file=sys.stderr, flush=True)
            report["return_attempts"] = []
            res = navigate_goal(report["return_attempts"], x=pose["x"], y=pose["y"],
                                yaw_deg=math.degrees(pose["yaw_rad"]), wait_for_snapshot=False)
            report["return_status"] = res.get("status")
            if res.get("status") != "succeeded":
                report["status"] = "return_failed"
                return report
        report["status"] = "completed"
    except KeyboardInterrupt:
        report.update(status="interrupted", error="No further goals. An active Nav2 goal may still be running.")
    except ValueError as exc:
        report.update(reason="invalid_state", error=str(exc))
    except OSError as exc:
        report.update(reason="unavailable", error=str(exc))
    except (RuntimeError, KeyError) as exc:
        report.update(reason="backend_error", error=str(exc))
    finally:
        if patrol_lock is not None:
            patrol_lock.close()
        report["success"] = report["status"] in ("completed", "dry_run", "nothing_pending")
        report["elapsed_s"] = round(time.monotonic() - t0, 2)
    return report
