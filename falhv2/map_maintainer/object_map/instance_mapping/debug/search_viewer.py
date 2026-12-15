"""Viser browser for live or saved semantic maps."""

from contextlib import contextmanager, nullcontext
from functools import partial
import logging
from threading import Event, Lock, Thread

import numpy as np

from ..config import SearchOptions
from ..models import Box
from ..semantics.verify import METHOD as VERIFIED
from ..semantics.general import METHOD as GENERAL
from ..semantics.consistency import METHOD as COMPLETE
from ..semantics.search import (CONFIDENCE_ADJUSTED_TOP_TWO, DUAL_MODEL_TOP_TWO, TOP_TWO_COSINE,
                                SnapshotSearch, matched_ids, text_result_method, validate_threshold)
from .http import serve_api
from .geometry import box_corners, box_edges


_MATCH_BOX = np.array([255, 210, 0], dtype=np.uint8)
_ACTIVE_BOX = np.array([80, 140, 210], dtype=np.uint8)
_HISTORY_BOX = np.array([110, 110, 110], dtype=np.uint8)
_VIEW_DIRECTION = np.array([1.0, -1.0, 0.7])
_VIEW_DIRECTION /= np.linalg.norm(_VIEW_DIRECTION)
_LOG = logging.getLogger(__name__)


class SearchViewer:
    def __init__(self, server, search, settings):
        self.server = server
        self.search = search
        self.settings = settings
        self.index = search.index
        self._ranker = None
        self._framed = set()
        self._lock = Lock()
        self._request = 0
        self._rows = None
        self._matches = []
        self._nodes = {}
        self._corners = {}

        gui = server.gui
        server.scene.set_up_direction("+z")
        gui.configure_theme(control_width="medium", show_share_button=False)
        self.text = gui.add_text("查询文本", "")
        self.templates = gui.add_checkbox("使用中英文描述模板", initial_value=settings.use_templates)
        self.history = gui.add_checkbox("包含已消失实例", initial_value=settings.include_absent)
        self.show_all_scores = gui.add_checkbox("在地图上显示未命中分数", initial_value=False)
        self.submit = gui.add_button("查询", color="blue")
        self.text_threshold = gui.add_number("文图阈值", settings.text_threshold, min=-1.0, max=1.0, step=0.01)
        clear = gui.add_button("清除查询")
        self.focus = gui.add_button("聚焦匹配实例", disabled=True)
        reset = gui.add_button("查看全部实例")
        self.status = gui.add_markdown("输入物体描述。")
        results_panel = gui.add_panel()
        with results_panel.add_tab("检索结果"):
            self.results = gui.add_markdown("")
        results_panel.dock_right()
        results_panel.set_width(330)
        gui.main_panel.dock_right()

        self._sync_geometry()
        self._publish()
        self.submit.on_click(self._search_text)
        self.history.on_update(self._update_display)
        self.show_all_scores.on_update(self._update_display)
        self.text_threshold.on_update(self._update_display)
        clear.on_click(self._clear)
        self.focus.on_click(self._focus_matches)
        reset.on_click(lambda event: self._reset_camera(event.client))
        server.on_client_connect(self._reset_camera)
        server.on_client_disconnect(self._forget_client)
        for client in server.get_clients().values():
            self._fit_visible(client)

    def _sync_geometry(self):
        ids = {row["id"] for row in self.index.instances}
        for gid in self._nodes.keys() - ids:
            for handle in self._nodes.pop(gid):
                handle.remove()
            self._corners.pop(gid)
        for row in self.index.instances:
            gid = row["id"]
            path = f"/instances/G{gid}"
            box = row["box"]
            corners = box_corners(Box(np.asarray(box["center"]), np.asarray(box["size"]), box["yaw"]))
            previous = self._corners.get(gid)
            self._corners[gid] = corners
            points, colors = self.index.geometry[gid]
            position = corners.mean(axis=0)
            position[2] = corners[:, 2].max() + 0.04
            if gid in self._nodes:
                cloud, outline, label = self._nodes[gid]
                if not np.array_equal(cloud.points, points):
                    cloud.points = points
                if not np.array_equal(cloud.colors, colors):
                    cloud.colors = colors
                if not np.array_equal(previous, corners):
                    outline.points = box_edges(corners)
                    label.position = tuple(position)
                continue
            visible = self.history.value or row["state"] != "absent"
            point_cloud = self.server.scene.add_point_cloud(
                path + "/points", points=points, colors=colors, point_size=self.settings.point_size,
                precision="float32", point_shading="flat", visible=visible,
            )
            outline = self.server.scene.add_line_segments(
                path + "/box", points=box_edges(corners), colors=self._box_color(row),
                thickness=2.0, thickness_units="screen", visible=visible,
            )
            label = self.server.scene.add_label(
                path + "/label", text=row["key"], position=tuple(position),
                anchor="bottom-center", depth_test=True, visible=visible,
            )
            self._nodes[gid] = (point_cloud, outline, label)

    @staticmethod
    def _box_color(row):
        return _HISTORY_BOX if row["state"] == "absent" else _ACTIVE_BOX

    def _publish(self):
        """Update the shared display. Call with the viewer lock held after startup."""
        history = self.history.value
        threshold = self.text_threshold.value
        rows = [row for row in self._rows or () if history or row["state"] != "absent"]
        self._matches = matched_ids(rows, threshold)
        highlighted = set(self._matches)
        scores = {row["id"]: row["score"] for row in rows}
        eligible_count = 0
        with self.server.atomic():
            for row in self.index.instances:
                gid = row["id"]
                points, outline, label = self._nodes[gid]
                visible = history or row["state"] != "absent"
                eligible_count += visible
                points.visible = outline.visible = label.visible = visible
                hit = gid in highlighted
                outline.colors = _MATCH_BOX if hit else self._box_color(row)
                outline.thickness = 5.0 if hit else 2.0
                score = scores.get(gid)
                show_score = score is not None and (hit or self.show_all_scores.value)
                score_text = f"  {score:.4f}" if show_score else ""
                label.text = f"{'★ ' if hit else ''}{row['key']}{score_text}"
            self.focus.disabled = not highlighted
            sections = [f"检索范围 **{eligible_count}** 个全局实例"]
            if self._rows is not None:
                method = text_result_method(self.search.text_method, rows)
                adjusted = self.search.text_method == CONFIDENCE_ADJUSTED_TOP_TWO
                dual = method == DUAL_MODEL_TOP_TWO
                score_name = {GENERAL: "多视角与类别得分", COMPLETE: "实例核验后得分",
                              VERIFIED: "属性核验后分数", TOP_TWO_COSINE: "最佳两视角平均余弦",
                              DUAL_MODEL_TOP_TWO: "双模型文图分数",
                              CONFIDENCE_ADJUSTED_TOP_TWO: "置信度校正文图分数"}.get(method, "最高视角余弦")
                sections.append(f"{score_name} > {threshold:g} · 命中 **{len(highlighted)}** 个")
                if not any(score is not None for score in scores.values()):
                    sections.append("当前范围暂无有效的语义向量。")
                if adjusted:
                    sections.append("基础模型有至少 8 个有效参考视角和完整检测置信度时，低于该实例置信度中位数的视角"
                                    "扣 0.005，再取最高两个分数的均值。")
                extra_columns = []
                if method == COMPLETE:
                    extra_columns.append(("实例核验前", "prior_score"))
                if method in (VERIFIED, GENERAL, COMPLETE):
                    extra_columns.append(("核验前分数", "visual_score"))
                if dual:
                    sections.append("两模型各自选视角，再按基础模型 87.5%、辅助模型 12.5% 合成。辅助模型不足两个有效视角的实例使用基础分数。")
                    extra_columns.extend([("基础分数", "primary_score"), ("辅助分数", "detail_score")])
                if adjusted:
                    extra_columns.append(("未校正合成分数" if dual else "原始余弦", "raw_score"))
                table = [f"| 排名 | 实例 | {score_name} |" + "".join(f" {name} |" for name, _ in extra_columns),
                         "| --- | --- | --- |" + " --- |" * len(extra_columns)]
                displayed = rows
                if self.settings.complete_search and not self.show_all_scores.value:
                    displayed = [row for row in rows if row["id"] in highlighted]
                for rank, row in enumerate(displayed, 1):
                    score = row["score"]
                    value = "N/A" if score is None else f"{score:.4f}"
                    star = "★ " if row["id"] in highlighted else ""
                    cells = f"| {star}{rank} | {row['key']} | {value} |"
                    for _, key in extra_columns:
                        extra = row.get(key)
                        cells += " N/A |" if extra is None else f" {extra:.4f} |"
                    table.append(cells)
                if displayed:
                    sections.append("\n".join(table))
            self.results.content = "\n\n".join(sections)

    def refresh(self):
        index = self.search.index
        with self._lock:
            if index is self.index:
                return
            self.index = index
            with self.server.atomic():
                self._sync_geometry()
            if self._ranker is not None:
                self._rows = self._rank_current(self._ranker)
            self._publish()
            for client in self.server.get_clients().values():
                if client.client_id not in self._framed:
                    self._fit_visible(client)

    def _rank_current(self, rank):
        return rank(include_absent=True, include_unscored=True, index=self.index)

    def _reset_camera(self, client):
        with self._lock:
            self._fit_visible(client)

    def _forget_client(self, client):
        with self._lock:
            self._framed.discard(client.client_id)

    def _update_display(self, _):
        with self._lock:
            try:
                validate_threshold(self.text_threshold.value)
            except ValueError:
                self.status.content = "阈值请输入 −1 到 1 之间的数字。"
                return
            self._publish()

    def _search_text(self, _):
        text = self.text.value
        if not text.strip():
            with self._lock:
                self.status.content = "请输入要查找的物体名称或描述。"
            return
        self._run_search(partial(self.search.rank_text, text, use_templates=self.templates.value,
                                 general_search=self.settings.general_search,
                                 complete_search=self.settings.complete_search,
                                 evidence_check=self.settings.evidence_check,
                                 bilingual_check=self.settings.bilingual_check,
                                 verify_matches=self.settings.verify_matches,
                                 use_label_vectors=self.settings.use_label_vectors))

    def _run_search(self, rank):
        with self._lock:
            self._request += 1
            request = self._request
            index = self.index
            self._ranker = None
            self.status.content = "正在检索…"
        try:
            rows = rank(include_absent=True, include_unscored=True, index=index)
        except Exception:
            _LOG.exception("Semantic query failed")
            with self._lock:
                if request == self._request:
                    self.status.content = "检索失败，请检查终端中的错误信息。"
            return
        with self._lock:
            if request == self._request:
                self._ranker = rank
                self.status.content = "检索完成。"
                self._rows = rows if self.index is index else self._rank_current(rank)
                self._publish()

    def _clear(self, _):
        with self._lock:
            self._request += 1
            self.text.value = ""
            self._rows = None
            self._ranker = None
            self.status.content = "输入物体描述。"
            self._publish()

    def _fit_visible(self, client):
        if client is not None:
            ids = [row["id"] for row in self.index.instances if self.history.value or row["state"] != "absent"]
            if ids:
                self._fit_camera(client, ids)
                self._framed.add(client.client_id)

    def _focus_matches(self, event):
        if event.client is not None:
            with self._lock:
                self._fit_camera(event.client, self._matches)

    def _fit_camera(self, client, ids):
        if not ids:
            return
        points = np.concatenate([self._corners[gid] for gid in ids])
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) * 0.5
        radius = max(float(np.linalg.norm(high - low)) * 0.5, 0.25)
        camera = client.camera
        half_fov = min(camera.fov * 0.5, np.arctan(np.tan(camera.fov * 0.5) * max(camera.aspect, 0.1)))
        distance = radius / np.sin(max(half_fov, 0.05)) * 1.2
        with client.atomic():
            camera.position = tuple(center + _VIEW_DIRECTION * distance)
            camera.look_at = tuple(center)
            camera.up_direction = (0.0, 0.0, 1.0)


@contextmanager
def open_search(search, settings, *, live=False):
    try:
        import viser
    except ImportError as exc:
        raise SystemExit("Install the web viewer with: python -m pip install viser==1.1.1") from exc
    settings = search.resolve_settings(settings)
    if settings.refresh_hz <= 0 or settings.point_size <= 0:
        raise ValueError("semantic_search.refresh_hz and semantic_search.point_size must be positive")
    validate_threshold(settings.text_threshold)
    server = viser.ViserServer(host=settings.host, port=settings.port, label="实例语义检索")
    stop = Event()
    try:
        viewer = SearchViewer(server, search, settings)

        def refresh():
            while not stop.wait(1.0 / settings.refresh_hz):
                try:
                    viewer.refresh()
                except Exception:
                    _LOG.exception("Failed to refresh the live semantic search viewer")

        worker = Thread(target=refresh, name="semantic-viewer-refresh", daemon=True) if live else None
        if worker is not None:
            worker.start()
        print(f"Semantic search: http://{settings.host}:{server.get_port()}", flush=True)
        try:
            yield viewer
        finally:
            stop.set()
            if worker is not None:
                worker.join()
    finally:
        server.stop()


def serve_search(map_dir, *, settings=None):
    settings = settings or SearchOptions()
    search = SnapshotSearch(map_dir, device=settings.device, load_geometry=True,
                            verify_matches=settings.verify_matches, use_label_vectors=settings.use_label_vectors)
    try:
        api = (serve_api(search, settings.host, settings.api_port, settings=settings)
               if settings.http_enabled else nullcontext())
        with api, open_search(search, settings):
            Event().wait()
    except KeyboardInterrupt:
        pass
