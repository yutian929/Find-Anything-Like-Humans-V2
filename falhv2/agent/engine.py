"""Concise L5 Active Search Agent: recall, en-route refresh, active step observation, and fallback search."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

from .base import AgentDecisionEngine
from .intent import ParsedIntent, parse_instruction
from .llm_client import OpenAICompatibleClient


def _xy_dist(a: list[float] | tuple[float, float], b: list[float] | tuple[float, float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class ActiveSearchAgentEngine(AgentDecisionEngine):
    """Closed-loop L5 object-finding agent built strictly on top of L4 CapabilityRegistry."""

    def __init__(self, cfg: dict[str, Any] | None = None, *, llm_client: Any = None):
        cfg = dict(cfg or {})
        self.max_visits = int(cfg.get("max_visits", 6))
        self.max_active_steps = int(cfg.get("max_active_steps", 2))
        self.enable_enroute_refresh = bool(cfg.get("enable_enroute_refresh", True))
        self.corridor_radius_m = float(cfg.get("corridor_radius_m", 0.8))
        self.auto_plan = bool(cfg.get("auto_plan", True))
        self.allow_navigation = bool(cfg.get("allow_navigation", True))
        self.llm = llm_client if llm_client is not None else OpenAICompatibleClient(cfg.get("llm"))

    def _verify_live_or_vlm(
        self,
        capabilities: Any,
        target: str,
        *,
        expected_xyz: list[float] | None = None,
        refreshed_anchor: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Verify whether `target` is visible right now via Valen live/refreshed check + optional VLM raw view."""
        diag_status = None

        # 1) Primary live RGB-D check via Valen
        try:
            live = capabilities.instant_search(target, expected_xyz=expected_xyz)
        except Exception as exc:
            live = {"status": "valen_unavailable", "error": str(exc)}
        if live.get("status") == "ok":
            diag = live.get("region_observation") or {}
            diag_status = diag.get("status")
            rows = live.get("results") or []
            if rows:
                hit = rows[0]
                return {
                    "found": True,
                    "method": "instant_search",
                    "location_xyz_m": hit.get("box", {}).get("center"),
                    "score": hit.get("score"),
                    "detail": live,
                }

        # 2) If an anchor snapshot was freshly captured on arrival, check that refreshed snapshot
        if refreshed_anchor is not None:
            si, yi = refreshed_anchor
            try:
                inc = capabilities.valen_search(target, only_views=[[si, yi]])
            except Exception as exc:
                inc = {"status": "valen_unavailable", "error": str(exc)}
            if inc.get("status") == "found_latest" and inc.get("match"):
                match = inc["match"]
                return {
                    "found": True,
                    "method": "refreshed_snapshot_valen",
                    "location_xyz_m": match.get("map_xyz_m_estimate"),
                    "score": match.get("present"),
                    "evidence_path": match.get("bbox_path") or match.get("rgb_path"),
                    "detail": inc,
                }

        # 3) Raw image multimodal VLM fallback (bypasses small Valen-0.8B false negatives)
        suggested_step = None
        if getattr(self.llm, "is_configured", False) and getattr(self.llm, "vision", False):
            obs = capabilities.capture_live_view(annotate_objects=True, include_base64=True)
            if obs.get("status") == "ok" and obs.get("image_base64"):
                verdict = self.llm.inspect_image(
                    obs["image_base64"], target, obs.get("visible_objects")
                )
                if isinstance(verdict, dict):
                    suggested_step = verdict.get("suggested_step")
                    if verdict.get("found"):
                        xyz = None
                        loc = None
                        if verdict.get("object_id") is not None:
                            loc = capabilities.localize_box_3d(
                                obs["frame_ref"], object_id=int(verdict["object_id"])
                            )
                        elif isinstance(verdict.get("bbox_norm"), list) and len(verdict["bbox_norm"]) == 4:
                            loc = capabilities.localize_box_3d(
                                obs["frame_ref"], bbox_norm=verdict["bbox_norm"]
                            )
                        if loc and loc.get("localized"):
                            xyz = loc.get("map_xyz_m")
                        return {
                            "found": True,
                            "method": "vlm_raw_live_view",
                            "location_xyz_m": xyz,
                            "score": verdict.get("confidence", 0.85),
                            "evidence_path": obs.get("annotated_path") or obs.get("rgb_path"),
                            "vlm_reason": verdict.get("reason"),
                            "detail": {"observation": {k: v for k, v in obs.items() if k != "image_base64"}, "vlm": verdict, "localization": loc},
                        }

        return {
            "found": False,
            "region_observation": diag_status,
            "suggested_step": suggested_step,
        }

    def _collect_candidates(
        self,
        capabilities: Any,
        intent: ParsedIntent,
        world: dict[str, Any],
        steps: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Recall ranked candidate stops from both snapshot.db (Valen) and object.db (SigLIP2 + VLM)."""
        candidates: list[dict[str, Any]] = []

        def _add_candidate(entry: dict[str, Any]) -> None:
            for prev in candidates:
                if (
                    entry.get("station_index") is not None
                    and (entry.get("station_index"), entry.get("yaw_index"))
                    == (prev.get("station_index"), prev.get("yaw_index"))
                ):
                    return
                if (
                    entry.get("expected_xyz") is not None
                    and prev.get("expected_xyz") is not None
                    and _xy_dist(entry["expected_xyz"], prev["expected_xyz"]) < 0.40
                ):
                    return
            candidates.append(entry)

        # A. Snapshot visual search
        try:
            valen_res = capabilities.valen_search(intent.target)
        except Exception as exc:
            valen_res = {"status": "valen_unavailable", "error": str(exc), "match": None, "matches": []}
        hits = valen_res.get("matches") or ([valen_res["match"]] if valen_res.get("match") else [])
        steps.append({
            "step": "valen_search",
            "query": intent.target,
            "status": valen_res.get("status"),
            "match_count": len(hits),
        })
        for hit in hits:
            _add_candidate({
                "source": f"snapshot_{hit.get('pass', 'latest')}",
                "station_index": int(hit["station_index"]),
                "yaw_index": int(hit["yaw_index"]),
                "expected_xyz": hit.get("map_xyz_m_estimate"),
                "score": float(hit.get("present", 0.0)),
            })

        # B. Fast 3D object vector search
        for term in intent.search_terms[:2]:
            vec_res = capabilities.vector_query(term, top_k=4)
            vec_rows = [r for r in (vec_res.get("results") or []) if r.get("id") in set(vec_res.get("matched_ids") or [])]
            steps.append({
                "step": "vector_query",
                "query": term,
                "status": vec_res.get("status"),
                "match_count": len(vec_rows),
            })
            for row in vec_rows:
                oid = int(row["id"])
                center = (row.get("box") or {}).get("center")
                try:
                    vp = capabilities.select_viewpoint(object_id=oid, top_k=1)
                    rec = vp.get("recommended")
                except Exception:
                    rec = None
                if rec is not None:
                    _add_candidate({
                        "source": "vector_3d_object",
                        "object_id": oid,
                        "station_index": rec.get("station_index"),
                        "yaw_index": rec.get("yaw_index"),
                        "x": rec.get("x"),
                        "y": rec.get("y"),
                        "yaw_deg": rec.get("yaw_deg"),
                        "expected_xyz": center or vp.get("target", {}).get("center_m"),
                        "score": float(row.get("score") or 0.0),
                    })

        # C. If Valen missed all snapshots and VLM vision is available, review up to 3 stored snapshots directly
        if not candidates and getattr(self.llm, "is_configured", False) and getattr(self.llm, "vision", False):
            fresh_views = capabilities.list_anchors(status_filter="fresh").get("views") or []
            for view in fresh_views[:3]:
                si, yi = int(view["station_index"]), int(view["yaw_index"])
                snap = capabilities.read_snapshot_view(si, yi, include_base64=True)
                if snap.get("status") != "ok" or not snap.get("image_base64"):
                    continue
                verdict = self.llm.inspect_image(snap["image_base64"], intent.target, snap.get("visible_objects"))
                if isinstance(verdict, dict) and verdict.get("found"):
                    xyz = None
                    if isinstance(verdict.get("bbox_norm"), list) and len(verdict["bbox_norm"]) == 4:
                        loc = capabilities.localize_box_3d(snap["frame_ref"], bbox_norm=verdict["bbox_norm"])
                        xyz = loc.get("map_xyz_m")
                    _add_candidate({
                        "source": "snapshot_vlm_rescue",
                        "station_index": si,
                        "yaw_index": yi,
                        "expected_xyz": xyz,
                        "score": float(verdict.get("confidence", 0.8)),
                    })
                    steps.append({"step": "vlm_snapshot_rescue", "anchor": [si, yi], "found": True})

        # D. Carrier furniture prior fallback when small object had zero direct hits
        if not candidates and intent.carrier_priors:
            carrier = intent.carrier_priors[0]
            try:
                c_res = capabilities.valen_search(carrier)
            except Exception:
                c_res = {"matches": [], "match": None}
            c_hits = c_res.get("matches") or ([c_res["match"]] if c_res.get("match") else [])
            steps.append({"step": "carrier_prior_search", "carrier": carrier, "match_count": len(c_hits)})
            for hit in c_hits[:2]:
                _add_candidate({
                    "source": f"carrier_prior:{carrier}",
                    "station_index": int(hit["station_index"]),
                    "yaw_index": int(hit["yaw_index"]),
                    "expected_xyz": hit.get("map_xyz_m_estimate"),
                    "score": float(hit.get("present", 0.0)),
                })

        # E. Auto-plan global anchors if map has objects & grid but no plan exists yet
        if world.get("plan_revision", 0) == 0 and self.auto_plan and world.get("has_grid") and world.get("object_count", 0) > 0:
            try:
                plan_res = capabilities.plan_anchors()
                steps.append({
                    "step": "plan_anchors",
                    "plan_revision": plan_res.get("plan_revision"),
                    "photo_count": plan_res.get("photo_count"),
                })
            except Exception as exc:
                steps.append({"step": "plan_anchors_skipped", "error": str(exc)})

        return candidates, valen_res

    def _navigate_stop(self, capabilities: Any, stop: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
        if stop.get("station_index") is not None and stop.get("yaw_index") is not None:
            return capabilities.navigate_to(
                station_index=int(stop["station_index"]),
                yaw_index=int(stop["yaw_index"]),
                wait_for_snapshot=True,
                dry_run=dry_run,
            )
        if stop.get("object_id") is not None and stop.get("x") is None:
            return capabilities.navigate_to(object_id=int(stop["object_id"]), dry_run=dry_run)
        return capabilities.navigate_to(
            x=float(stop["x"]),
            y=float(stop["y"]),
            yaw_deg=float(stop.get("yaw_deg", 0.0)),
            wait_for_snapshot=False,
            dry_run=dry_run,
        )

    def _save_trace(self, outputs_dir: Path | None, payload: dict[str, Any]) -> str | None:
        if outputs_dir is None:
            return None
        try:
            missions_dir = Path(outputs_dir) / "missions"
            missions_dir.mkdir(parents=True, exist_ok=True)
            out_file = missions_dir / f"mission_{int(time.time() * 1000)}.json"
            out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return str(out_file)
        except OSError:
            return None

    def run(
        self,
        instruction: str,
        capabilities: Any,
        *,
        allow_navigation: bool | None = None,
        dry_run_nav: bool = False,
        max_visits: int | None = None,
        max_active_steps: int | None = None,
        enable_enroute_refresh: bool | None = None,
    ) -> dict[str, Any]:
        if capabilities is None:
            raise ValueError("ActiveSearchAgentEngine requires a CapabilityRegistry instance")

        can_move = self.allow_navigation if allow_navigation is None else bool(allow_navigation)
        visit_budget = self.max_visits if max_visits is None else max(0, int(max_visits))
        step_budget = self.max_active_steps if max_active_steps is None else max(0, int(max_active_steps))
        use_enroute = self.enable_enroute_refresh if enable_enroute_refresh is None else bool(enable_enroute_refresh)

        steps: list[dict[str, Any]] = []
        intent = parse_instruction(instruction, llm_client=self.llm)
        llm_info = self.llm.status_summary() if hasattr(self.llm, "status_summary") else {"configured": getattr(self.llm, "is_configured", False)}
        steps.append({"step": "parse_instruction", **intent.to_dict(), "llm_backend": llm_info})

        world = capabilities.get_world_status()
        steps.append({
            "step": "get_world_status",
            "object_count": world.get("object_count", 0),
            "anchor_views": world.get("anchor_views"),
            "services": world.get("services"),
        })

        # 1. Zero-motion immediate live check (target might already be in front of the robot)
        l2_live = can_move or bool((world.get("services") or {}).get("robot_adapter_online"))
        if not intent.recall_only and not getattr(capabilities, "replaying", False) and l2_live:
            immediate = self._verify_live_or_vlm(capabilities, intent.target)
            steps.append({"step": "initial_live_check", "found": immediate["found"], "method": immediate.get("method")})
            if immediate["found"]:
                pose = None
                try:
                    pose = capabilities.get_robot_pose()
                except Exception:
                    pass
                out = {
                    "status": "found_live",
                    "found_stage": "initial_live_view",
                    "instruction": instruction,
                    "target": intent.target,
                    "location_xyz_m": immediate.get("location_xyz_m"),
                    "robot_pose": pose,
                    "method": immediate.get("method"),
                    "visited_count": 0,
                    "summary": f"已在当前视野内直接找到「{intent.target}」，无需移动。",
                    "steps": steps,
                }
                trace_path = self._save_trace(getattr(capabilities, "outputs_dir", None), out)
                if trace_path:
                    out["trace_path"] = trace_path
                return out

        # 2. Dual-map candidate recall
        memory_candidates, valen_res = self._collect_candidates(capabilities, intent, world, steps)

        if intent.recall_only:
            hit = valen_res.get("match")
            status = "recalled_from_memory" if hit else "not_found_in_memory"
            summary = (
                f"历史记忆显示「{intent.target}」曾出现在锚点 ({hit['station_index']}, {hit['yaw_index']})。"
                if hit
                else f"当前记忆快照与3D物体库中尚未记录到「{intent.target}」。"
            )
            return {
                "status": status,
                "instruction": instruction,
                "target": intent.target,
                "location_xyz_m": hit.get("map_xyz_m_estimate") if hit else None,
                "candidates": memory_candidates,
                "visited_count": 0,
                "summary": summary,
                "steps": steps,
            }

        # Build fallback patrol queue of unvisited/stale anchor views ordered by proximity
        all_views = capabilities.list_anchors().get("views") or []
        patrol_views = [v for v in all_views if v.get("status") in ("unvisited", "stale")]
        cur_pose = None
        try:
            cur_pose = capabilities.get_robot_pose()
            rx, ry = float(cur_pose["x"]), float(cur_pose["y"])
            patrol_views.sort(
                key=lambda v: (0 if v["status"] == "unvisited" else 1, math.hypot(v["position"][0] - rx, v["position"][1] - ry))
            )
        except Exception:
            pass

        patrol_stops = [
            {
                "source": f"patrol_{v['status']}",
                "station_index": int(v["station_index"]),
                "yaw_index": int(v["yaw_index"]),
                "expected_xyz": None,
                "score": 0.0,
            }
            for v in patrol_views
        ]

        if not can_move:
            return {
                "status": "candidates_ready" if (memory_candidates or patrol_stops) else "not_found_in_memory",
                "navigation_enabled": False,
                "instruction": instruction,
                "target": intent.target,
                "memory_candidates": memory_candidates,
                "pending_patrol_count": len(patrol_stops),
                "visited_count": 0,
                "summary": f"已检索「{intent.target}」并生成 {len(memory_candidates)} 个记忆候选点（当前禁用移动）。",
                "steps": steps,
            }

        # 3. Active closed-loop navigation: en-route refresh -> arrive & verify -> move_step look-around -> continue
        checked_anchors: set[tuple[int, int]] = set()
        visited_count = 0
        refuted_memory_count = 0
        search_queue = [*memory_candidates, *patrol_stops]

        for stop in search_queue:
            if visited_count >= visit_budget:
                break
            anchor_key = (
                (int(stop["station_index"]), int(stop["yaw_index"]))
                if stop.get("station_index") is not None and stop.get("yaw_index") is not None
                else None
            )
            if anchor_key is not None and anchor_key in checked_anchors:
                continue

            # 3a. Plan en-route opportunistic snapshot refreshes along the corridor
            if use_enroute and (anchor_key is not None or (stop.get("x") is not None and stop.get("y") is not None)):
                try:
                    wp_plan = (
                        capabilities.plan_waypoints(
                            station_index=anchor_key[0],
                            yaw_index=anchor_key[1],
                            corridor_radius_m=self.corridor_radius_m,
                            max_waypoints=2,
                        )
                        if anchor_key is not None
                        else capabilities.plan_waypoints(
                            x=float(stop["x"]),
                            y=float(stop["y"]),
                            yaw_deg=float(stop.get("yaw_deg", 0.0)),
                            corridor_radius_m=self.corridor_radius_m,
                            max_waypoints=2,
                        )
                    )
                except Exception:
                    wp_plan = {"status": "skipped", "enroute_waypoints": []}

                enroute_list = wp_plan.get("enroute_waypoints") or []
                if enroute_list:
                    steps.append({
                        "step": "plan_waypoints",
                        "towards": list(anchor_key) if anchor_key else [stop.get("x"), stop.get("y")],
                        "enroute_anchors": [[w["station_index"], w["yaw_index"]] for w in enroute_list],
                    })
                for wp in enroute_list:
                    wkey = (int(wp["station_index"]), int(wp["yaw_index"]))
                    if wkey in checked_anchors:
                        continue
                    en_nav = capabilities.navigate_to(
                        station_index=wkey[0], yaw_index=wkey[1], wait_for_snapshot=True, dry_run=dry_run_nav
                    )
                    checked_anchors.add(wkey)
                    steps.append({
                        "step": "enroute_refresh",
                        "anchor": list(wkey),
                        "nav_status": en_nav.get("status"),
                        "snapshot_refreshed": en_nav.get("snapshot_refreshed"),
                    })
                    if not dry_run_nav and en_nav.get("status") == "succeeded":
                        ref_arg = wkey if en_nav.get("snapshot_refreshed") else None
                        en_check = self._verify_live_or_vlm(capabilities, intent.target, refreshed_anchor=ref_arg)
                        if en_check["found"]:
                            pose = capabilities.get_robot_pose()
                            out = {
                                "status": "found_live",
                                "found_stage": "enroute_waypoint",
                                "instruction": instruction,
                                "target": intent.target,
                                "location_xyz_m": en_check.get("location_xyz_m"),
                                "matched_anchor": list(wkey),
                                "robot_pose": pose,
                                "method": en_check.get("method"),
                                "visited_count": visited_count + 1,
                                "summary": f"在顺路刷新途经锚点 {list(wkey)} 时提前找到了「{intent.target}」！",
                                "steps": steps,
                            }
                            trace_path = self._save_trace(getattr(capabilities, "outputs_dir", None), out)
                            if trace_path:
                                out["trace_path"] = trace_path
                            return out

            # 3b. Navigate to the candidate stop itself
            try:
                nav_res = self._navigate_stop(capabilities, stop, dry_run=dry_run_nav)
            except Exception as exc:
                steps.append({"step": "navigate_error", "stop": stop, "error": str(exc)})
                continue

            visited_count += 1
            if anchor_key is not None:
                checked_anchors.add(anchor_key)
            steps.append({
                "step": "navigate_to_candidate",
                "visit_number": visited_count,
                "source": stop.get("source"),
                "anchor": list(anchor_key) if anchor_key else None,
                "object_id": stop.get("object_id"),
                "nav_status": nav_res.get("status"),
                "snapshot_refreshed": nav_res.get("snapshot_refreshed"),
            })
            if dry_run_nav or nav_res.get("status") != "succeeded":
                continue

            # 3c. Verify on arrival using fresh observation
            ref_anchor = anchor_key if (anchor_key is not None and nav_res.get("snapshot_refreshed")) else None
            verify = self._verify_live_or_vlm(
                capabilities,
                intent.target,
                expected_xyz=stop.get("expected_xyz"),
                refreshed_anchor=ref_anchor,
            )
            steps.append({
                "step": "verify_on_arrival",
                "found": verify["found"],
                "method": verify.get("method"),
                "region_observation": verify.get("region_observation"),
            })
            if verify["found"]:
                pose = capabilities.get_robot_pose()
                out = {
                    "status": "found_live",
                    "found_stage": "arrival_verify",
                    "instruction": instruction,
                    "target": intent.target,
                    "location_xyz_m": verify.get("location_xyz_m") or stop.get("expected_xyz"),
                    "matched_anchor": list(anchor_key) if anchor_key else None,
                    "robot_pose": pose,
                    "method": verify.get("method"),
                    "visited_count": visited_count,
                    "summary": f"已导航到位并现场确认找到「{intent.target}」（共核查 {visited_count} 处位置）。",
                    "steps": steps,
                }
                trace_path = self._save_trace(getattr(capabilities, "outputs_dir", None), out)
                if trace_path:
                    out["trace_path"] = trace_path
                return out

            # 3d. Local active observation via `move_step` before giving up on a candidate
            is_memory_candidate = not str(stop.get("source", "")).startswith("patrol_")
            region_obs = verify.get("region_observation")
            should_look_around = step_budget > 0 and (
                is_memory_candidate
                or region_obs in ("occluded_by_closer_surface", "out_of_fov", "surface_at_expected_depth")
                or verify.get("suggested_step") is not None
            )
            if should_look_around:
                planned_steps: list[tuple[str, float]] = []
                hint = verify.get("suggested_step")
                if hint in ("turn_left", "turn_right"):
                    planned_steps.append((hint, 25.0))
                elif hint == "forward":
                    planned_steps.append(("forward", 0.25))
                planned_steps.extend([("turn_left", 25.0), ("turn_right", 50.0), ("forward", 0.25)])

                executed_steps = 0
                for act, amt in planned_steps:
                    if executed_steps >= step_budget:
                        break
                    step_res = capabilities.move_step(act, amount=amt, capture_after=False, dry_run=dry_run_nav)
                    executed_steps += 1
                    steps.append({
                        "step": "active_move_step",
                        "action": act,
                        "amount": amt,
                        "status": step_res.get("status"),
                    })
                    if step_res.get("status") != "succeeded":
                        continue
                    recheck = self._verify_live_or_vlm(
                        capabilities, intent.target, expected_xyz=stop.get("expected_xyz")
                    )
                    if recheck["found"]:
                        pose = capabilities.get_robot_pose()
                        out = {
                            "status": "found_live",
                            "found_stage": "active_move_step",
                            "instruction": instruction,
                            "target": intent.target,
                            "location_xyz_m": recheck.get("location_xyz_m") or stop.get("expected_xyz"),
                            "robot_pose": pose,
                            "method": recheck.get("method"),
                            "visited_count": visited_count,
                            "summary": f"通过局部主动调整视角（{act}）现场确认找到「{intent.target}」！",
                            "steps": steps,
                        }
                        trace_path = self._save_trace(getattr(capabilities, "outputs_dir", None), out)
                        if trace_path:
                            out["trace_path"] = trace_path
                        return out

            # 3e. Not found at this stop -> record negative evidence and continue to next candidate
            if is_memory_candidate:
                refuted_memory_count += 1
            steps.append({
                "step": "continue_next_candidate",
                "visit_number": visited_count,
                "reason": region_obs or "target_not_present_at_viewpoint",
            })

        # 4. Budget reached or all candidates checked without confirmation
        final_status = (
            "dry_run_completed"
            if dry_run_nav
            else ("checked_prior_absent" if refuted_memory_count > 0 else "not_found_in_budget")
        )
        summary = (
            f"已完成「{intent.target}」的导航预检（共预检 {visited_count} 处候选点）。"
            if dry_run_nav
            else (
                f"已前往核查 {visited_count} 处位置（其中 {refuted_memory_count} 处原记忆位置已不再有该物体），暂未找到「{intent.target}」。"
                if refuted_memory_count > 0
                else f"已在预算内巡检 {visited_count} 处位置，暂未找到「{intent.target}」。"
            )
        )
        out = {
            "status": final_status,
            "instruction": instruction,
            "target": intent.target,
            "location_xyz_m": None,
            "visited_count": visited_count,
            "refuted_memory_count": refuted_memory_count,
            "summary": summary,
            "steps": steps,
        }
        trace_path = self._save_trace(getattr(capabilities, "outputs_dir", None), out)
        if trace_path:
            out["trace_path"] = trace_path
        return out
