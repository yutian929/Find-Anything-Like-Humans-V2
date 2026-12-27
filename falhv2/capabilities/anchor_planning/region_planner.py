"""Camera-constrained 3D clustering and finite station/yaw cover for archived maps."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist

from falhv2.config import anchor_observation_quality, validate_region_settings
from .anchor_candidates import CandidateResult, yaw_grid
from .anchor_selector import select_anchors
from .observation_model import PointCamera, validate_objects
from .observation_region import camera_poses
from .region_geometry import frustum, hull_mesh, planes, render_depth, screen_boxes, station_pool


@dataclass
class Cluster:
    members: tuple[int, ...]
    views: set[int]
    children: tuple = ()


def cluster_tree(boxes, views, cfg):
    """Nearest-first merging with hard span and common camera-pose constraints.

    Keep the merge tree so failed occlusion tests can split a group without
    losing the feasible singletons. No target is ever thrown away as noise.
    """
    nodes = [Cluster((i,), set(v)) for i, v in enumerate(views)]
    if not nodes:
        return []
    centers = boxes.mean(axis=1)
    low, high = boxes.min(axis=1), boxes.max(axis=1)
    gap = np.maximum(low[:, None] - high, low - high[:, None])
    close = np.linalg.norm(gap.clip(min=0), axis=2) <= cfg["max_link_gap_m"]
    spans = ((cdist(centers[:, :2], centers[:, :2]) <= cfg["max_xy_span_m"]) &
             (np.abs(centers[:, 2, None] - centers[:, 2]) <= cfg["max_z_span_m"]))
    pairs = sorted((np.linalg.norm(centers[i]-centers[j]), i, j)
                   for i, j in combinations(range(len(nodes)), 2) if close[i, j] and spans[i, j])
    for _, i, j in pairs:
        a, b = nodes[i], nodes[j]
        if a is b or not spans[np.ix_(a.members, b.members)].all():
            continue
        common = a.views & b.views
        if not common:
            continue
        joined = Cluster(tuple(sorted(a.members + b.members)), common, (a, b))
        for k in joined.members:
            nodes[k] = joined
    return [node for i, node in enumerate(nodes) if i == node.members[0]]


def _score(metrics, cfg):
    # Each term lies in [0, 1]. Prefer detail, clearance to the image boundary,
    # exposed area and diversity of visible members at equal resource cost.
    w = cfg["score_weights"]
    return (w["visibility"] * metrics["visible_fraction"] + w["members"] * metrics["visible_member_fraction"]
            + w["margin"] * 2 * metrics["border_fraction"]
            + w["detail"] * min(1., metrics["reference_px_ratio"]/cfg["detail_saturation"])) / sum(w.values())


def _choose(candidates, stations, keys, limit):
    solution = select_anchors(candidates, stations, keys, time_limit_s=limit)
    # Recover a well-framed representative after resource-only MILP reduction.
    # Replace a whole station only when all the original action supports survive.
    chosen = {}
    occupied = {a["station_index"] for a in solution["anchors"]}
    for anchor in solution["anchors"]:
        original = anchor["station_index"]
        targets = [set(v["object_ids"]) for v in anchor["observations"]]
        options = []
        for si, angles in candidates.supports.items():
            if si in occupied and si != original:
                continue
            picks = []
            for need in targets:
                choices = [(sum(candidates.scores[si][y][k] for k in sorted(need)), -y)
                           for y, ids in angles.items() if need <= ids]
                if not choices:
                    break
                picks.append(max(choices))
            if len(picks) == len(targets):
                options.append((sum(s for s, _ in picks), -si, tuple(-y for _, y in picks)))
        _, neg_si, yaws = max(options)
        si = -neg_si
        occupied.remove(original)
        occupied.add(si)
        chosen[si] = sorted(set(yaws))
    return chosen, solution


def plan_regions(scene, robot, calibration, pose, planner):
    begin = perf_counter()
    cfg = planner["region_planning"]
    validate_region_settings(cfg)
    camera = PointCamera({**calibration, "observation_quality": anchor_observation_quality(planner)})
    objects = scene["objects"]
    validate_objects(objects)
    boxes = np.asarray([obj["obb"]["corners_map"] for obj in objects], dtype=float)
    if objects and (boxes.shape != (len(objects), 8, 3) or not np.isfinite(boxes).all()):
        raise ValueError("OBB corners must be finite")
    boxes = boxes.reshape(-1, 8, 3)
    meshes = [hull_mesh(b) for b in boxes]
    equations = [planes(b) for b in boxes]
    stations, safe, stats = station_pool(scene, robot, camera, pose, cfg)
    yaws = yaw_grid(cfg["yaw_step_deg"])
    ny = len(yaws)
    xy = np.asarray([s.position for s in stations]).reshape(-1, 2)
    origins, rotations = camera_poses(camera, np.repeat(xy, ny, axis=0), np.tile(yaws, len(stations)))
    diagnostics = []
    valid, borders, rects = screen_boxes(camera, boxes, origins, rotations, cfg, diagnostics=diagnostics)
    for p in equations:
        bad = set(np.flatnonzero(np.all(origins @ p[:, :3].T + p[:, 3] <= 0, axis=1)).tolist())
        if bad:
            for visible in valid:
                visible.difference_update(bad)
    roots = cluster_tree(boxes, valid, cfg)
    station_row = {s.index: i for i, s in enumerate(stations)}
    centers = boxes.mean(axis=1)

    def depth(j, width):
        return render_depth(camera, origins[j], rotations[j], equations, rects[j], width)

    def measure(node, j, image):
        m = image.measure(node.members, cfg)
        m["border_fraction"] = min(borders[i][j] for i in node.members)
        z = max((centers[list(node.members)]-origins[j]) @ rotations[j, :, 2])
        m["reference_px"] = float(min(camera.fx, camera.fy) * cfg["reference_size_m"] / z)
        m["reference_px_ratio"] = m["reference_px"] / cfg["min_reference_px"]
        m["score"] = _score(m, cfg)
        return m

    # Render each requested camera image once per level. A failed joint observation
    # splits along the original merges. Only these smaller tasks request new views.
    pending, groups = roots, []
    while pending:
        jobs = defaultdict(list)
        passing = [{} for _ in pending]
        for i, node in enumerate(pending):
            for j in node.views:
                jobs[j].append(i)
        for j, tasks in sorted(jobs.items()):
            image = depth(j, cfg["sample_width"])
            for i in tasks:
                m = measure(pending[i], j, image)
                if m["qualified"]:
                    passing[i][j] = m["score"]
        retry = []
        for node, votes in zip(pending, passing):
            if not votes and node.children:
                retry.extend(node.children)
            else:
                groups.append((node, votes))
        pending = retry
    groups.sort(key=lambda item: item[0].members[0])
    pool = CandidateResult([s.index for s in stations], yaws, {}, {})
    regions, nodes = [], {}
    for index, (node, votes) in enumerate(groups, 1):
        key = f"R{index:02d}"
        nodes[key] = node
        for j, score in votes.items():
            si, yi = stations[j//ny].index, j % ny
            pool.supports.setdefault(si, {}).setdefault(yi, set()).add(key)
            pool.scores.setdefault(si, {}).setdefault(yi, {})[key] = score
        regions.append(dict(id=key, object_ids=[objects[i]["id"] for i in node.members],
                            mesh=hull_mesh(boxes[list(node.members)]),
                            geometry_views=len(node.views), candidate_views=len(votes)))
    stats.update(yaw_count=ny, action_count=len(origins), initial_regions=len(roots),
                 sampling_seconds=perf_counter()-begin)
    max_retry = planner["max_audit_retries"]
    if type(max_retry) is not int or max_retry < 0:
        raise ValueError("max_audit_retries must be a nonnegative integer")
    history = []
    for attempt in range(max_retry+1):
        chosen, sol = _choose(pool, stations, list(nodes), planner["selection_time_limit_s"])
        rejected, anchors = [], []
        for si, dirs in sorted(chosen.items()):
            row = station_row[si]
            views = []
            for yi in dirs:
                j = row*ny + yi
                image = depth(j, cfg["audit_width"])
                confirmed = {}
                for key in sorted(pool.supports[si][yi]):
                    m = measure(nodes[key], j, image)
                    if m["qualified"]:
                        confirmed[key] = m
                    else:
                        rejected.append([si, yi, key])
                if not confirmed:
                    continue
                # Only explicitly observed members count as expected individual IDs.
                members = sorted(i for key in confirmed for i in nodes[key].members)
                visible = [objects[i]["id"] for i in members
                           if image.counts[i]*image.pixel_area >= cfg["member_pixels"]]
                o, r = origins[j], rotations[j]
                # The range gate is radial and applies to member centers. A deep
                # object can extend beyond it. Draw the cone through the last vertex.
                last_z = float(np.max((boxes[members] - o) @ r[:, 2]))
                far = max(camera.max_distance, last_z)
                views.append(dict(yaw_index=yi, yaw_rad=yaws[yi], yaw_deg=float(np.degrees(yaws[yi])),
                                  region_ids=list(confirmed),
                                  region_metrics=confirmed, visible_member_ids=visible,
                                  optical_center=o.tolist(), optical_rotation=r.tolist(),
                                  frustum_depth_m=far, frustum_far=frustum(camera, o, r, far),
                                  frustum_inner=frustum(camera, o, r, far, cfg["frame_margin"])))
            if views:
                station = stations[row]
                anchors.append(dict(station_index=si, position=list(station.position),
                                    component_id=station.region_id, cell=list(station.cell), observations=views))
        history.append(dict(rejected=rejected, selected_cost=sol["selected_cost"]))
        if not rejected or attempt == max_retry:
            break
        for si, yi, key in rejected:
            pool.supports[si][yi].remove(key)
            if not pool.supports[si][yi]:
                del pool.supports[si][yi]
            if not pool.supports[si]:
                del pool.supports[si]
    views = [v for a in anchors for v in a["observations"]]
    covered = {key for v in views for key in v["region_ids"]}
    member_ids = {k for v in views for k in v["visible_member_ids"]}
    for region in regions:
        if region["id"] in covered:
            reason = None
        elif not region["geometry_views"]:
            # An unsupported member never merges, so this region is a singleton.
            gates = diagnostics[nodes[region["id"]].members[0]]
            reason = ("outside_range" if not gates["in_range"] else
                      "no_common_framing" if not gates["framed"] else
                      "insufficient_detail" if not gates["detailed"] else "blocked_origin")
        elif not region["candidate_views"]:
            reason = "insufficient_visibility"
        else:
            reason = "audit_rejected"
        region.update(covered=reason is None, failure_reason=reason)
    stats.update(total_seconds=perf_counter()-begin)
    optimization = dict(sol["optimization"])
    optimization["unsupported_region_ids"] = optimization.pop("unsupported_object_ids")
    return dict(method="convex_hull_region_cover_v1", status=("empty_targets" if not nodes else
                "complete" if len(covered) == len(nodes) else "partial"),
                object_count=len(objects), region_count=len(nodes), covered_region_count=len(covered),
                anchor_count=len(anchors), photo_count=len(views), visible_member_count=len(member_ids),
                covered_region_ids=sorted(covered), uncovered_region_ids=sorted(set(nodes)-covered),
                visible_member_ids=sorted(member_ids), anchors=anchors, regions=regions, statistics=stats,
                audit=dict(width=cfg["audit_width"], attempts=history, unresolved=bool(rejected)),
                optimization=optimization, baseline_cost=sol["baseline_cost"],
                objects=[dict(id=o["id"], mesh=mesh, view_counts=gates)
                         for o, mesh, gates in zip(objects, meshes, diagnostics)]), safe
