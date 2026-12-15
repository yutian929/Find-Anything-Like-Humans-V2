"""Plan a station tour and refresh each requested snapshot through L4 navigation."""

from __future__ import annotations

from collections import defaultdict
import fcntl
from functools import lru_cache
import math
import sys
import time

from .anchor_planning.regions_extractor import GridMap
from .navigation.grid_routing import build_safe_grid, dijkstra_from_cell
from falhv2.robot_adapter.client import RobotAdapterClient
from falhv2.robot_adapter.models import GridData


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


def _distances_from_pose(pose, grid, spec):
    if not all(math.isfinite(pose[k]) for k in ("x", "y", "yaw_rad")):
        raise ValueError("Cannot patrol with an invalid robot pose")
    built = build_safe_grid(grid, spec)
    if built is None:
        raise ValueError("Cannot build a traversable grid from L2")
    world, _, safe, _ = built
    start = world.world_to_cell(pose["x"], pose["y"])
    if not safe[start]:
        raise ValueError("Current pose outside the traversable area. Check localization and clearance.")
    dist, _ = dijkstra_from_cell(world, safe, start)
    return world, safe, dist


def plan_route(views, pose, grid, spec, return_home=False):
    """Optimize safe-grid travel first, then group and order the yaw goals at each stop."""
    world, safe, dist = _distances_from_pose(pose, grid, spec)
    origin = -1  # Station indices in anchor plans are zero-based.
    positions = {origin: (pose["x"], pose["y"])}
    groups = defaultdict(dict)
    for v in views:
        s = v["station_index"]
        xy = tuple(v["position"])
        if positions.setdefault(s, xy) != xy:
            raise ValueError(f"Inconsistent positions at station {s}")
        groups[s][v["yaw_index"]] = v["yaw_rad"]
    cells = {s: world.world_to_cell(*p) for s, p in positions.items()}
    reachable = [s for s in groups if math.isfinite(dist[cells[s]])]
    skipped = [{"station_index": s, "yaw_indices": list(groups[s])}
               for s in groups if s not in reachable]
    distances = {origin: {s: float(dist[cells[s]]) for s in reachable}}
    for s in reachable:
        field, _ = dijkstra_from_cell(world, safe, cells[s])
        distances[s] = {t: float(field[cells[t]]) for t in reachable}
        distances[s][origin] = distances[origin][s]
    order = _order(reachable, origin, origin if return_home else None,
                   lambda i, j: distances[i][j]) if reachable else []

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
                      "leg_m": round(distances[prev][s], 3)})
        prev, heading = s, angles[yaws[-1]]
    home_m = distances[origin][prev] if order and return_home else 0.0
    return {"route": route, "unreachable": skipped,
            "solver": "held_karp" if len(order) <= 12 else "nearest_neighbor",
            "return_leg_m": round(home_m, 3),
            "estimated_distance_m": round(sum(s["leg_m"] for s in route) + home_m, 3)}


def _check_plan_geometry(plan, grid: GridData):
    if "grid_geometry" in plan:
        if plan["grid_geometry"] != grid.geometry():
            raise ValueError("Grid geometry changed since anchor planning")
        return
    # Earlier plans recorded the original cell and world coordinates at each station.
    world = GridMap.from_scene({"grid": grid.to_scene_grid()})
    for anchor in plan["anchors"]:
        if "cell" not in anchor:
            raise ValueError("Cannot verify grid geometry. Run falhv2 plan-anchors.")
        if math.dist(world.cell_to_world(anchor["cell"]), anchor["position"]) > 1e-5:
            raise ValueError("Grid geometry changed since anchor planning")


def _read_grid(client) -> GridData:
    raw = client.get_occupancy_grid()
    if not raw or not raw.get("map_id") or not raw.get("content_sha256"):
        raise RuntimeError("Live grid or map identity unavailable")
    try:
        grid = GridData(**raw)
        world = GridMap.from_scene({"grid": raw})
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid live occupancy grid") from exc
    if (world.width, world.height) != (grid.width, grid.height):
        raise ValueError("Live grid dimensions do not match the data")
    if grid.content_digest(world.rows, world.resolution, world.origin) != grid.content_sha256:
        raise ValueError("Occupancy grid changed or incomplete: checksum mismatch")
    return grid


def _recheck_paths(reg, grid, stops, yaw_offset, home):
    # The safe grid is undirected. One search proves connectivity between
    # every remaining stop, even if the original shortest paths are gone.
    world, _, dist = _distances_from_pose(reg.get_robot_pose(), vars(grid), reg.robot_client.get_robot_spec())
    blocked = []
    for i, stop in enumerate(stops):
        if not math.isfinite(dist[world.world_to_cell(*stop["position"])]):
            yaws = stop["yaw_indices"][yaw_offset:] if i == 0 else stop["yaw_indices"]
            blocked.append({"station_index": stop["station_index"], "yaw_indices": yaws})
    home_blocked = home is not None and not math.isfinite(dist[world.world_to_cell(home["x"], home["y"])])
    return blocked, home_blocked


def _check_writer(reg):
    """A live map-daemon holds an exclusive flock on this particular map."""
    path = reg.db_path.with_name(reg.db_path.name + ".writer.lock")
    if path.is_file():
        with path.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return
    raise RuntimeError("No map-daemon for this map. Check bash falhv2.sh status and FALHV2_SESSION.")


def patrol_anchors(reg, *, pending=False, dry_run=False, return_home=False, timeout_s=None):
    """Do not dispatch another goal until navigation and capture both succeed."""
    t0 = time.monotonic()
    report = {"status": "error", "dry_run": dry_run, "mode": "pending" if pending else "all",
              "return_home": return_home, "refreshed": 0, "visits": []}
    db = reg.snapshots
    client = reg.robot_client
    token = db.anchor_plan_change_token()

    def check_plan():
        if token != db.anchor_plan_change_token():
            raise RuntimeError("Anchor plan changed. Preview the new route before continuing.")
        if not dry_run and isinstance(client, RobotAdapterClient):
            _check_writer(reg)

    def record_check(live, remaining, blocked, home_blocked=False):
        event = {"grid_revision": live.revision, "remaining_views": remaining,
                 "unreachable": list(blocked), "home_unreachable": home_blocked}
        report.setdefault("grid_revalidations", []).append(event)
        if blocked or home_blocked:
            report["status"] = "unreachable"
            targets = [f"station {stop['station_index']}" for stop in blocked]
            if home_blocked:
                targets.append("start pose")
            raise RuntimeError(f"Grid changed. No safe path to {', '.join(targets)}.")
        print(f"Grid {live.revision} revalidated, {remaining} views remaining", file=sys.stderr, flush=True)

    def check_remaining(stop_index, yaw_offset=0):
        nonlocal verified_sha
        live = _read_grid(client)
        if db.validate_active_plan(live_map_id=live.map_id) != planned_grid_sha:
            raise RuntimeError("Anchor plan changed during patrol")
        if live.geometry() != grid.geometry():
            raise ValueError("Grid geometry changed during patrol")
        if live.content_sha256 != verified_sha:
            blocked, home_blocked = _recheck_paths(
                reg, live, route[stop_index:], yaw_offset, pose if return_home else None)
            report["unreachable"].extend(blocked)
            record_check(live, count - report["refreshed"], blocked, home_blocked)
            verified_sha = live.content_sha256
        check_plan()

    try:
        if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("--timeout-s must be positive and finite")
        if reg.replaying:
            raise ValueError("Anchor patrol requires a live session")
        views = reg.list_anchors()["views"]
        if not views:
            raise ValueError("No anchor views. Check FALHV2_SESSION or run falhv2 plan-anchors.")
        report.update(plan_revision=views[0]["plan_revision"], total_views=len(views))
        if pending:
            views = [v for v in views if v["status"] in ("unvisited", "stale")]
        report["requested"] = len(views)
        if not views:
            report.update(status="nothing_pending", route=[], unreachable=[], estimated_distance_m=0)
            return report
        if isinstance(client, RobotAdapterClient):
            try:
                health = client.health(timeout_s=1.0)
            except TimeoutError:
                health = {}
            if not health.get("grid_ready") or not health.get("rgbd_ready"):
                if dry_run:
                    report["offline_views"] = [[v["station_index"], v["yaw_index"]] for v in views]
                raise RuntimeError("L2 grid/RGB-D not ready. Check bash robot.sh status. No route without live pose.")
        check_plan()
        grid = _read_grid(client)
        planned_grid_sha = db.validate_active_plan(live_map_id=grid.map_id)
        if not planned_grid_sha:
            raise ValueError("Anchor plan has no grid checksum")
        if planned_grid_sha != grid.content_sha256:
            _check_plan_geometry(db.read_anchor_plan(), grid)
        pose = reg.get_robot_pose()
        report["start_pose"] = {k: pose[k] for k in ("x", "y", "yaw_rad")}
        report.update(plan_route(views, pose, vars(grid), client.get_robot_spec(), return_home))
        route = report["route"]
        count = sum(len(stop["yaw_indices"]) for stop in route)
        report.update(reachable_views=count, station_count=len(route))
        check_plan()
        verified_sha = grid.content_sha256
        if planned_grid_sha != verified_sha:
            record_check(grid, len(views), report["unreachable"])
        if dry_run:
            report["status"] = "dry_run" if route else "unreachable"
            return report
        if not route:
            report["status"] = "unreachable"
            return report
        print(f"Patrol: {count}/{len(views)} views, {len(route)} stations, "
              f"{report['estimated_distance_m']:.2f} m, skipped {report['unreachable']}", file=sys.stderr)
        for i, stop in enumerate(route):
            s = stop["station_index"]
            for j, y in enumerate(stop["yaw_indices"]):
                check_remaining(i, j)
                print(f"[{report['refreshed']+1}/{count}] station={s} yaw={y}", file=sys.stderr, flush=True)
                visit = {"station_index": s, "yaw_index": y}
                report["visits"].append(visit)
                res = reg.navigate_to(station_index=s, yaw_index=y, timeout_s=timeout_s,
                                      wait_for_snapshot=True)
                visit.update(nav_status=res.get("status"), snapshot_refreshed=bool(res.get("snapshot_refreshed")))
                if res.get("status") != "succeeded" or not visit["snapshot_refreshed"]:
                    visit["details"] = {k: res[k] for k in ("error", "xy_error_m", "yaw_error_deg") if k in res}
                    report.update(status="navigation_failed" if res.get("status") != "succeeded"
                                  else "snapshot_not_refreshed", failed_view=visit)
                    return report
                if token != db.anchor_plan_change_token():
                    raise RuntimeError("Anchor plan changed during navigation")
                report["refreshed"] += 1
                print(f"  snapshot refreshed ({report['refreshed']}/{count})", file=sys.stderr, flush=True)
        if return_home:
            check_remaining(len(route))
            print("Returning to start pose", file=sys.stderr, flush=True)
            res = reg.navigate_to(x=pose["x"], y=pose["y"], yaw_deg=math.degrees(pose["yaw_rad"]),
                                  timeout_s=timeout_s, wait_for_snapshot=False)
            report["return_status"] = res.get("status")
            if res.get("status") != "succeeded":
                report["status"] = "return_failed"
                return report
        report["status"] = "partial" if report["unreachable"] else "completed"
    except KeyboardInterrupt:
        report.update(status="interrupted", error="No further goals. An active Nav2 goal may still be running.")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        report["error"] = str(exc)
    finally:
        report["elapsed_s"] = round(time.monotonic() - t0, 2)
    return report
