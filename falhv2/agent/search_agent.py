"""Native L5 search policy. Each instruction has private state and an optional event sink."""

from __future__ import annotations

from copy import deepcopy
import time
from typing import Callable

from PIL import Image

from falhv2.config import validate_search_agent_v1
from .base import AgentDecisionEngine
from .memory import candidates, reject_view
from .planner import Planner
from .verifier import conservative_checks, live_rgb, verdict


class SearchAgentV1(AgentDecisionEngine):
    """Share only the planner between tasks. L4 owns all sensing, search and motion."""

    def __init__(self, settings: dict, *, planner=None):
        self.config = deepcopy(settings.get("v1"))
        validate_search_agent_v1(self.config)
        self.allow_navigation = settings.get("allow_navigation", True)
        self.planner = planner

    def run(
        self,
        instruction: str,
        capabilities,
        *,
        reference_image: Image.Image | None = None,
        on_step: Callable[[dict], None] | None = None,
        allow_navigation: bool | None = None,
        dry_run_nav: bool = False,
        max_visits: int | None = None,
        max_active_steps: int | None = None,
        enable_enroute_refresh: bool | None = None,
    ) -> dict:
        """Run one goal. V1 visits selected anchors directly, with no en-route detours."""
        if capabilities is None or (not instruction.strip() and reference_image is None):
            raise ValueError("V1 requires L4 capabilities and a goal")
        limits = dict(self.config["limits"])
        if max_visits is not None:
            limits["max_visits"] = max(0, int(max_visits))
        if max_active_steps is not None:
            limits["max_local_moves"] = max(0, int(max_active_steps))
        recall_only = (
            dry_run_nav
            or not self.allow_navigation
            or allow_navigation is False
            or getattr(capabilities, "replaying", False)
        )
        if self.planner is None:
            self.planner = Planner(self.config)
        task = _SearchTask(self.planner, limits, capabilities, on_step, reference_image)
        return task.run(instruction, recall_only=recall_only)


class _SearchTask:
    """The model may only select from the controller's bounded menu."""

    def __init__(self, planner, limits, capabilities, on_step=None, reference=None):
        self.planner = planner
        self.limits = limits
        self.reg = capabilities
        self.on_step = on_step
        self.ref = reference
        self.live_image = None
        self.live_xyz = None
        self.live_frame = None
        self.steps = []
        self.views = []
        self.visited = []
        self.seen_context = []
        self.at = None
        self.motion = 0
        self.arrival = None
        self.arrival_n = None
        self.quality_excluded = set()
        self.last_region = None
        self.ncalls = 0
        self.visit_time = None

    def add(self, tool, args, basis, obs, started, source="controller", choice=None):
        row = dict(
            number=len(self.steps) + 1,
            tool=tool,
            source=source,
            args=args,
            basis=basis,
            result=obs,
            elapsed=round(time.monotonic() - started, 3),
            selection=choice,
        )
        self.steps.append(row)
        if self.on_step is not None:
            self.on_step(deepcopy(row))
        return obs

    def select(self, options, default, basis):
        if not options or default not in options:
            raise ValueError("Bad tool menu")
        if len(options) == 1:
            return dict(id=default, basis=basis, source="controller", options=options, latency=0)
        state = dict(
            request=self.instruction,
            goal=self.plan,
            views=self.views,
            visited=self.visited,
            context_hits=[
                dict(
                    reference=r["args"]["query"],
                    frames=[c["frame"] for c in r["result"]["candidates"]],
                )
                for r in self.steps
                if r["tool"] == "visual-search" and r["args"].get("only_views")
            ],
            history=[
                dict(
                    tool=r["tool"],
                    args=r["args"],
                    obs={k: v for k, v in r["result"].items() if k not in ("candidates", "raw")},
                )
                for r in self.steps[-8:]
            ],
            location=self.at and self.at["id"],
            remaining_visits=self.limits["max_visits"] - len(self.visited),
        )
        started = time.monotonic()
        try:
            r, attempts = self.planner.choose(state, options)
            return dict(
                **r,
                options=options,
                attempts=attempts,
                source=self.planner.text.name,
                latency=round(time.monotonic() - started, 3),
            )
        except ValueError:
            return dict(
                id=default,
                basis="动作格式不合规，执行受限默认动作。" + basis,
                source="format_fallback",
                options=options,
                attempts=self.planner.limit,
                latency=round(time.monotonic() - started, 3),
            )

    def call(self, tool, args, basis, fn, choice=None):
        if self.ncalls >= self.limits["max_actions"]:
            raise Budget()
        self.ncalls += 1
        started = time.monotonic()
        obs = fn()
        return self.add(
            tool,
            args,
            choice["basis"] if choice else basis,
            obs,
            started,
            choice["source"] if choice else "controller",
            choice,
        )

    def archive(
        self, text, scope=None, choice=None, basis="先查存档，沿用原生 Valen 的顺序和判定。"
    ):
        def invoke():
            r = self.reg.valen_search(text, only_views=scope)
            hits = candidates(r["matches"], self.limits)
            if not scope:
                self.views = hits
            checked = r["checked"]
            return dict(
                status=r["status"],
                latest=sum(c["pass"] == "latest" for c in checked),
                historical=sum(c["pass"] != "latest" for c in checked),
                matched=len(r["matches"]),
                max_initial=round(max((c["image_present"] for c in checked), default=0.0), 4),
                candidates=hits,
            )

        return self.call("visual-search", dict(query=text, only_views=scope), basis, invoke, choice)

    def recall(self):
        raw = self.instruction.strip().rstrip(".")
        full = self.ref is None and raw.lower() != self.target
        self.archive(
            raw if full else self.target,
            basis="先用完整描述查库，保留与旧流程可比的检索结果。"
            if full
            else "用解析出的类别查询锚点快照库。",
        )
        if full and not self.views:
            menu = {"category": "Retry visual-search with only " + self.target}
            if self.plan["attributes"]:
                menu["attribute"] = "Retry visual-search with one appearance phrase and category"
            else:
                menu["inspect"] = "Check current camera by category first"
            choice = self.select(menu, "category", "完整描述未召回候选，放宽查询再核实实例。")
            if choice["id"] == "inspect":
                if self.live("快照未命中，检查现场。", choice):
                    return True
            elif choice["id"] == "attribute":
                self.archive(self.plan["attributes"][0] + " " + self.target, choice=choice)
            if not self.views:
                self.archive(
                    self.target,
                    choice=choice if choice["id"] == "category" else None,
                    basis="仍无候选，用类别单独召回，保留原始约束。",
                )
        return False

    def live(self, basis, choice=None, expected=None):
        def invoke():
            r = self.reg.instant_search(self.target, expected_xyz=expected)
            if r.get("status") != "ok":
                raise ObservationUnavailable(r.get("status", "unknown"))
            m = (r["results"] or [None])[0]
            region = (r.get("region_observation") or {}).get("status")
            self.last_region = region
            self.live_xyz = m and m["box"]["center"]
            self.live_found = bool(m)
            self.live_frame = m and m["presence"]["frame_id"]
            self.live_image = live_rgb(r) if m and self.requires_check else None
            if m and self.visit_time is None:
                self.visit_time = self.live_frame
            return dict(
                found=bool(m),
                score=round(m["score"], 4) if m else None,
                box=m and m["presence"]["bbox_xyxy_px"],
                xyz=self.live_xyz,
                region=region,
            )

        return self.call(
            "instant-search",
            dict(query=self.target, mode="accurate", expected_xyz=expected),
            basis,
            invoke,
            choice,
        )["found"]

    def check_attributes(self):
        if not (self.ref or self.plan["attributes"] or self.plan["relations"]):
            self.checks = []
            return
        if self.ncalls >= self.limits["max_actions"]:
            raise Budget()
        self.ncalls += 1
        start = time.monotonic()
        image = self.live_image
        if image is None:
            raise ObservationUnavailable("rgb_unavailable")
        data, n = self.planner.inspect(self.plan, image, self.ref, self.arrival)
        data["arrival_frame"] = self.arrival_n if not self.ref else None
        conservative_checks(data, self.steps, self.at, self.plan)

        self.checks = data["checks"]
        data.update(attempts=n, status=verdict(self.checks, True))
        self.add(
            "verify-constraints",
            dict(frame=self.live_frame, reference=bool(self.ref), category=self.target),
            "单独核对外观、关系和参考图。无法辨认时保留未知。",
            data,
            start,
            self.planner.eye.name,
        )

    def reserve(self):
        return self.limits["min_return_calls"] + int(self.requires_check)

    def review_views(self):
        # A small, clipped image cannot resolve fine appearance. A new landmark or
        # a different object hypothesis still justifies additional inspection.
        if not self.at:
            return
        used = self.at
        w, h = self.live_image.size
        refs = {
            c["frame"]
            for r in self.steps
            if r["tool"] == "visual-search" and r["args"]["only_views"]
            for c in r["result"]["candidates"]
        }
        results = []
        for candidate in self.alternatives():
            newer = candidate["frame"] in refs and used["frame"] not in refs
            reason = reject_view(used, candidate, w, h, self.limits, newer)
            if reason:
                self.quality_excluded.add(candidate["id"])
            results.append(
                dict(
                    id=candidate["id"],
                    station=candidate["station"],
                    pixels=candidate["pixels"],
                    group=candidate["group"],
                    reason=reason or "保留可用视角",
                )
            )
        if results:
            self.add(
                "review-views",
                dict(current=used["id"], frame=used["frame"], pixels=used["pixels"]),
                "对照已到站视角，核对备选图是否提供更清晰的细节或新的参照物。",
                dict(
                    views=results,
                    excluded=sorted(self.quality_excluded),
                    remaining=self.limits["max_actions"] - self.ncalls,
                ),
                time.monotonic(),
            )

    def approach(self):
        if (
            not self.live_xyz
            or not self.limits["approach_on_live"]
            or self.ncalls + self.reserve() > self.limits["max_actions"]
        ):
            return
        xyz = self.live_xyz

        def invoke():
            r = self.reg.approach(
                xyz,
                stand_off_m=self.limits["stop_distance_m"],
                tolerance_m=self.limits["approach_tolerance_m"],
                increment_m=self.limits["approach_increment_m"],
                min_move_m=self.limits["min_approach_m"],
            )
            return dict(status=r["status"], remaining_m=r.get("remaining_m"))

        result = self.call(
            "approach",
            dict(target=xyz, stand_off_m=self.limits["stop_distance_m"]),
            "根据现场深度估计的位置靠近，并检查停止点的画面。",
            invoke,
        )
        if result["status"] not in ("within_range", "no_approach"):
            self.live_found = False
            self.live("移动后重新确认，旧帧的命中不能代替当前观测。", expected=xyz)

    def alternatives(self):
        return (
            [
                v
                for v in self.views
                if v["id"] not in self.visited and v["id"] not in self.quality_excluded
            ]
            if len(self.visited) < self.limits["max_visits"]
            else []
        )

    def dispatch(self):
        if self.ncalls + self.reserve() > self.limits["max_actions"]:
            raise Budget()
        avail = self.alternatives()
        if not avail:
            return False
        menu = {
            v["id"]: f"Navigate to S{v['station']} at saved yaw to verify candidate {v['group']}"
            for v in avail
        }
        refs = {
            f"R{i + 1}": r["reference"]
            for i, r in enumerate(self.plan["relations"])
            if r["reference"] not in self.seen_context
        }
        if len(self.seen_context) < self.limits["max_context_checks"]:
            menu.update(
                {
                    k: "Look for context landmark " + name + " in candidate snapshots before travel"
                    for k, name in refs.items()
                }
            )
        if (
            self.at
            and self.motion < self.limits["max_local_moves"]
            and self.last_region
            in (
                "out_of_fov",
                "occluded_by_closer_surface",
                "surface_at_expected_depth",
                "depth_invalid",
            )
        ):
            menu.update(left="Adjust camera left", right="Adjust camera right")
        choice = self.select(menu, avail[0]["id"], "优先复看未访问的原生命中视角。")
        k = choice["id"]
        if k in refs:
            self.seen_context.append(refs[k])
            scope = [
                [v["station"], v["yaw"]] for v in self.views[: self.limits["max_snapshot_checks"]]
            ]
            self.archive(refs[k], scope, choice)
        elif k in ("left", "right"):
            self.motion += 1
            args = dict(action="turn_" + k, amount=self.limits["yaw_step_deg"])
            self.call(
                "move-step",
                args,
                "局部调向",
                lambda: dict(status=self.reg.move_step(**args, capture_after=False)["status"]),
                choice,
            )
            self.live("视角变化后再次检查目标。", expected=self.at["xyz"])
        else:
            v = next(x for x in avail if x["id"] == k)
            self.visited.append(k)
            args = dict(station_index=v["station"], yaw_index=v["yaw"])

            def move():
                r = self.reg.navigate_to(**args)
                return dict(
                    status=r["status"],
                    refreshed=r.get("snapshot_refreshed", False),
                    remaining_m=r.get("remaining_m"),
                    frame=v["frame"],
                )

            result = self.call("navigate", args, "按候选站位与方向导航。", move, choice)
            if result["status"] == "succeeded":
                self.at = v
                self.live("到站后用新采集的 RGB-D 核实类别和位置。", expected=v["xyz"])
        return True

    def finish(self, status, basis, choice=None):
        resolution = verdict(self.checks, self.live_found)
        if self.live_found and self.requires_check and not self.checks:
            resolution = "unverified"
        self.add(
            "finish",
            {},
            choice["basis"] if choice else basis,
            dict(status=status, evidence=resolution, visits=len(self.visited)),
            time.monotonic(),
            choice["source"] if choice else "controller",
            choice,
        )
        return dict(
            status=status,
            evidence=resolution,
            instruction=self.instruction,
            target=self.target,
            location_xyz_m=self.live_xyz if self.live_found else None,
            candidates=self.views,
            visited=self.visited,
            checks=self.checks,
            found_at=self.visit_time,
            plan=self.plan,
            steps=self.steps,
        )

    def run(self, instruction, *, recall_only):
        self.instruction = instruction
        self.live_found = False
        self.checks = []
        start = time.monotonic()
        self.plan, attempts = self.planner.parse(instruction, [self.ref] if self.ref else [])
        self.target = self.plan["category"]
        self.requires_check = bool(self.ref or self.plan["attributes"] or self.plan["relations"])
        self.add(
            "parse-goal",
            dict(request=instruction, input_type="reference_rgb" if self.ref else "original_text"),
            "提取目标类别。将属性与相对位置保留为独立待核实条件。",
            dict(**self.plan, attempts=attempts),
            start,
            self.planner.eye.name if self.ref else self.planner.text.name,
        )
        try:
            if recall_only:
                self.archive(self.target, basis="仅查快照记忆，保留待核实条件，不发送移动指令。")
                return self.finish(
                    "recalled_from_memory" if self.views else "not_found_in_memory",
                    "返回快照候选，尚未现场核实。",
                )
            if not self.recall():
                self.live("先在原地检查，避免重复前往已经可见的目标。")
            while True:
                if self.live_found:
                    # Capture only after a live class hit. Keep the first frame as context.
                    self.arrival = self.live_image
                    self.arrival_n = self.live_frame
                    self.approach()
                    if self.live_found:
                        self.check_attributes()
                        state = verdict(self.checks, True)
                        if state in ("category_confirmed", "constraints_confirmed"):
                            return self.finish("confirmed", "现场命中并完成已声明条件的核对。")
                        self.review_views()
                        distinct = [
                            v
                            for v in self.alternatives()
                            if not self.at or v["group"] != self.at["group"]
                        ]
                        menu = {}
                        if (
                            self.alternatives()
                            and self.ncalls + self.reserve() <= self.limits["max_actions"]
                        ):
                            menu["retry"] = (
                                "Check an unvisited view; prefer a different instance if available."
                            )
                        if (
                            not distinct
                            and state == "unresolved"
                            and self.limits["allow_partial_stop"]
                        ):
                            menu["partial"] = (
                                "Stop with unresolved details at a live candidate, explicitly without identity confirmation."
                            )
                        if state == "conflict" or not menu:
                            menu["abstain"] = (
                                "Stop without a verified identity because evidence is conflicting or insufficient."
                            )
                        choice = self.select(
                            menu,
                            "retry" if "retry" in menu else next(iter(menu)),
                            "没有更可靠的新候选，保留不确定性。",
                        )
                        if choice["id"] != "retry":
                            return self.finish(choice["id"], "", choice)
                        self.add(
                            "replan",
                            {},
                            choice["basis"],
                            dict(status=state),
                            time.monotonic(),
                            choice["source"],
                            choice,
                        )
                        self.live_found = False
                        self.checks = []
                if not self.dispatch():
                    return self.finish(
                        "unresolved", "可用候选或访问次数已耗尽。没有足够证据断言物体不存在。"
                    )
        except ObservationUnavailable as exc:
            return self.finish("observation_unavailable", f"缺少现场观测，停止本次搜索（{exc}）。")
        except Budget:
            return self.finish("budget", "达到本项工具调用上限，停止且不报告确认。")


class ObservationUnavailable(Exception):
    pass


class Budget(Exception):
    pass
