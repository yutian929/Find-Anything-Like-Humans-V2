"""Live Viser search over owned global-instance snapshots.

SigLIP inference runs in process_queries(), called by the pipeline thread.
An explicitly injected verifier owns its separate model on a lazy query worker.
Viser callbacks enqueue requests; a separate worker owns scene handles and scores
CPU snapshots. Neither callback nor rendering code accesses the mutable registry.
"""
from __future__ import annotations

from collections import OrderedDict
import html
from pathlib import Path
import threading
import time

import numpy as np

from .rerun_visualizer import BOX_EDGES, PALETTE
from .semantic_query import encode_query
from .preset_vectors import PresetVectorStore, encoder_signature


def rank_instances(instances, text_vector):
    """Return (global ID, max cosine or None, winning reference index or None).

    Scores are raw cosines, not probabilities. Invalid references are skipped;
    even negative valid scores rank ahead of N/A. Ties use the global ID.
    """
    query = np.asarray(text_vector, dtype=np.float32)
    norm = np.linalg.norm(query)
    if query.ndim != 1 or not np.isfinite(query).all() or not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError('Text encoder returned an invalid vector')
    query = query / norm
    rows = []
    for instance in instances:
        best, best_ref = None, None
        for index, feature in enumerate(instance['features']):
            if feature is None:
                continue
            feature = np.asarray(feature, dtype=np.float32)
            if feature.shape != query.shape or not np.isfinite(feature).all():
                continue
            length = np.linalg.norm(feature)
            if not np.isfinite(length) or length <= 1e-8:
                continue
            score = float(np.clip((feature / length) @ query, -1., 1.))
            if best is None or score > best:
                best, best_ref = score, index
        rows.append((instance['id'], best, best_ref))
    return sorted(rows, key=lambda row: (row[1] is None, -row[1] if row[1] is not None else 0., row[0]))


def cosine_result(ranked, query, threshold=.10, query_source='text'):
    """Threshold raw cosines without treating them as presence probabilities."""
    valid = [gid for gid, score, _ in ranked if score is not None]
    matched = [gid for gid, score, _ in ranked if score is not None and score > threshold]
    return dict(method='raw_cosine', status='ranked' if valid else 'uncertain',
                query_source=query_source, threshold=threshold, matched_ids=matched,
                query=query, ranked_ids=valid, top_ids=valid[:1], accepted_ids=[],
                uncertain_ids=[gid for gid, _, _ in ranked], pending_ids=[], complete=True,
                rows=[dict(id=gid, score=score, raw_cosine=score, ref=ref,
                           decision='ranked' if score is not None else 'uncertain',
                           reason='原始余弦相似度' if score is not None else '无有效参考语义特征')
                      for gid, score, ref in ranked],
                reason=('★ 表示原始余弦严格超过当前阈值；不代表已确认同一物体。'
                        if valid else '暂无具有有效语义向量的实例，无法排序。'),
                scope='registered_instances_only', scene_absence_supported=False)


class SemanticSearchViewer:
    def __init__(self, cfg, *, verification_factory=None):
        self.cfg = cfg
        refresh_hz = float(cfg.get('refresh_hz', 2.))
        self.point_size = float(cfg.get('point_size', .008))
        if not np.isfinite(refresh_hz) or refresh_hz <= 0:
            raise ValueError('semantic_search.refresh_hz must be positive')
        if not np.isfinite(self.point_size) or self.point_size <= 0:
            raise ValueError('semantic_search.point_size must be positive')
        self._interval = 1. / refresh_hz
        self._last_update = -float('inf')
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = False
        self._instances = []
        self._request_id = 0
        self._revision = 0
        self._pending = None
        self._query = ''
        self._templates = bool(cfg.get('use_templates', False))
        self._include_absent = bool(cfg.get('include_absent', False))
        self._vector = None
        self._query_source = 'text'
        self._text_threshold = self._valid_threshold(cfg.get('text_image_threshold', .10))
        self._image_threshold = self._valid_threshold(cfg.get('image_image_threshold', .70))
        self._preset_id = None
        preset_path = Path(cfg.get('preset_directory', 'data/preset_vectors'))
        if not preset_path.is_absolute():
            preset_path = Path(__file__).resolve().parents[1] / preset_path
        self.preset_store = PresetVectorStore(preset_path)
        self.annotation = None
        self._preset_options = {}
        self._status = '输入文本并点击“查询”。等待全局实例注册。'
        self._cache = OrderedDict()
        self._encoder_owner = None
        self._encoder_model_id = None
        self.last_result = None
        self._verification = None
        self._verification_active = False
        if verification_factory is not None:
            from .query_verification import QueryVerification
            self._verification = QueryVerification(verification_factory)
        self._nodes = {}
        self._framed_clients = set()
        self._focus_requests = []

        # Optional dependency: disabled search never imports or starts Viser.
        import viser
        self.server = viser.ViserServer(
            host=str(cfg.get('host', '127.0.0.1')), port=int(cfg.get('port', 8080)),
            label='全局实例语义检索',
        )
        self.server.scene.set_up_direction('+z')
        self.server.gui.configure_theme(control_width='medium', show_share_button=False)
        self.query_input = self.server.gui.add_text('查询文本', initial_value='')
        self.template_input = self.server.gui.add_checkbox('使用原始英文文本模板', initial_value=self._templates)
        self.history_input = self.server.gui.add_checkbox('包含已消失实例', initial_value=self._include_absent)
        self.search_button = self.server.gui.add_button('查询', color='blue')
        self.text_threshold_input = self.server.gui.add_number(
            '文图阈值（严格大于）', self._text_threshold, min=-1., max=1., step=.01)
        self.image_threshold_input = self.server.gui.add_number(
            '图图阈值（严格大于）', self._image_threshold, min=-1., max=1., step=.01)
        with self.server.gui.add_folder('预定义检索'):
            self.preset_input = self.server.gui.add_dropdown('已有视觉样本类型', options=('暂无样本',))
            self.preset_search_button = self.server.gui.add_button('使用预定义向量检索', disabled=True)
            self.preset_refresh_button = self.server.gui.add_button('刷新样本列表')
        self.clear_button = self.server.gui.add_button('清除查询')
        self.focus_button = self.server.gui.add_button('聚焦匹配实例', disabled=True)
        self.reset_button = self.server.gui.add_button('查看全部实例')
        self.status_text = self.server.gui.add_markdown(self._status)
        self.results_panel = self.server.gui.add_panel()
        with self.results_panel.add_tab('检索结果'):
            self.results_text = self.server.gui.add_markdown('当前全局实例：0')
        # Right-docked columns are inserted from the edge inward: results stay
        # at the far right, with the existing controls immediately to their left.
        self.results_panel.dock_right()
        self.results_panel.set_width(330)
        self.server.gui.main_panel.dock_right()
        self.server.gui.add_markdown(
            '鼠标拖动旋转，右键拖动平移，滚轮缩放。\n\n'
            '支持中文物体名称、颜色描述及“帮我找…”、“…在哪里”等问法。\n\n'
            '★ 黄色框表示原始余弦严格超过当前查询方式的阈值。点云保留 RGB。\n\n'
            '完整描述直接参与编码；分数是余弦相似度，不是概率，不作颜色单独核验或目标不存在判定。\n\n'
            '默认仅检索尚未确认消失的实例；勾选“包含已消失实例”可检索保留期内的 `absent` 历史。'
            '遮挡、离开视野和状态未确定的实例仍参与检索。查询和阈值在所有连接的浏览器之间共享。')

        @self.text_threshold_input.on_update
        def text_threshold(_):
            self.set_threshold('text', self.text_threshold_input.value)

        @self.image_threshold_input.on_update
        def image_threshold(_):
            self.set_threshold('image', self.image_threshold_input.value)

        @self.preset_refresh_button.on_click
        def refresh_presets(_):
            self.refresh_presets()

        @self.preset_search_button.on_click
        def search_preset(_):
            with self._lock:
                sample_id = self._preset_options.get(self.preset_input.value)
            if sample_id is not None:
                self.submit_preset(sample_id)

        @self.history_input.on_update
        def include_history(_):
            self.set_include_absent(self.history_input.value)

        @self.search_button.on_click
        def search(_):
            self.submit_query(self.query_input.value, self.template_input.value)

        @self.clear_button.on_click
        def clear(_):
            self.query_input.value = ''
            self.submit_query('', self.template_input.value)

        @self.focus_button.on_click
        def focus(event):
            self._queue_focus(event.client, True)

        @self.reset_button.on_click
        def reset(event):
            self._queue_focus(event.client, False)

        @self.server.on_client_connect
        def connected(_):
            self._wake.set()

        self.refresh_presets()
        annotation_cfg = cfg.get('annotation', {})
        if annotation_cfg.get('enabled', False):
            from .region_annotation import RegionAnnotation
            self.annotation = RegionAnnotation(self.preset_store, annotation_cfg, self.refresh_presets)
            try:
                port = self.annotation.start(str(cfg.get('host', '127.0.0.1')),
                                             annotation_cfg.get('port', 8081))
                # Resolve the hostname in the browser so LAN access also works.
                redirect = ("<script>const u=new URL(parent.location.href);"
                            f"u.port='{port}';u.pathname='/';u.search='';u.hash='';"
                            "location.replace(u.href);</script>")
                with self.server.gui.add_folder('原始图像与样本采集', expand_by_default=True):
                    self.server.gui.add_html(
                        '<iframe title="原图标注" style="width:100%;height:650px;border:0" '
                        f'srcdoc="{html.escape(redirect, quote=True)}"></iframe>')
            except Exception:
                self.annotation.close()
                self.server.stop()
                raise
        self._worker = threading.Thread(target=self._run, name='semantic-search-viewer', daemon=True)
        self._worker.start()
        print(f'[semantic_search] http://{self.server.get_host()}:{self.server.get_port()}', flush=True)

    @staticmethod
    def _valid_threshold(value):
        value = float(value)
        if not np.isfinite(value) or not -1. <= value <= 1.:
            raise ValueError('相似度阈值必须在 [-1, 1] 范围内')
        return value

    def set_threshold(self, source, value):
        value = self._valid_threshold(value)
        if source not in ('text', 'image'):
            raise ValueError('未知查询方式')
        with self._lock:
            if source == 'text':
                self._text_threshold = value
            else:
                self._image_threshold = value
            self._revision += 1
            self.last_result = None
        self._wake.set()

    def refresh_presets(self):
        records = self.preset_store.list()
        options = {f'{r["label"]} [{r["id"][:8]}]': r['id'] for r in records}
        with self._lock:
            self._preset_options = options
        selected = self.preset_input.value
        self.preset_input.options = tuple(options) or ('暂无样本',)
        if selected in options:
            self.preset_input.value = selected
        self.preset_search_button.disabled = not options

    def submit_preset(self, sample_id):
        """Loading/validation happens on the shared encoder thread, like text queries."""
        with self._lock:
            self._request_id += 1
            self._revision += 1
            self._query_source = 'image'
            self._preset_id = sample_id
            self._query = '预定义视觉样本'
            self._vector = None
            self.last_result = None
            self._pending = (self._request_id, sample_id, False)
            self._status = '等待加载预定义向量…'
        self._wake.set()

    def publish_frame(self, frame):
        if self.annotation is not None:
            self.annotation.publish_frame(frame)

    def process_region_jobs(self, sam2, encoder):
        if self.annotation is not None:
            self.annotation.process_jobs(sam2, encoder)

    def submit_query(self, text, use_templates):
        """Latest request wins, including requests submitted during inference."""
        text = str(text)
        has_text = bool(text.strip())
        with self._lock:
            self._request_id += 1
            self._revision += 1
            self._query, self._templates = text, bool(use_templates)
            self._query_source = 'text'
            self._vector = None
            self.last_result = None
            self._pending = (self._request_id, text, bool(use_templates)) if has_text else None
            self._status = '等待文本编码…' if has_text else '输入物体名称或描述并点击“查询”。'
        self._wake.set()

    def set_include_absent(self, value):
        """Change global-instance eligibility; retain the already encoded query."""
        with self._lock:
            self._include_absent = bool(value)
            self._revision += 1
            self.last_result = None
        self._wake.set()

    def process_queries(self, encoder):
        """Encode complete descriptions between frames on the encoder's thread."""
        model_id = getattr(encoder, 'model_id', None)
        model_id = model_id if isinstance(model_id, str) else None
        with self._lock:
            if self._closed:
                return
            changed_encoder = (self._encoder_owner is not None and
                (self._encoder_owner is not encoder or self._encoder_model_id != model_id))
            self._encoder_owner, self._encoder_model_id = encoder, model_id
            if changed_encoder:
                self._cache.clear()
                self._request_id += 1
                self._revision += 1
                self._vector = None
                self.last_result = None
                text = self._query
                payload = self._preset_id if self._query_source == 'image' else text
                self._pending = (self._request_id, payload, self._templates) if payload else None
                self._status = '编码器已变化，等待重新编码…' if text.strip() else self._status
            request, self._pending = self._pending, None
            source = self._query_source
        if request is None:
            return
        request_id, text, templates = request
        key = (text, templates)
        try:
            started = time.perf_counter()
            if source == 'image':
                vector, record = self.preset_store.load(text, encoder_signature(encoder))
                display_query = record['label']
                cached = False
            else:
                display_query = text
                vector = self._cache.get(key)
                cached = vector is not None
                if vector is None:
                    vector = encode_query(encoder, text, templates)
                    rank_instances([], vector)
                    self._cache[key] = vector
                    if len(self._cache) > 32:
                        self._cache.popitem(last=False)
                self._cache.move_to_end(key)
            elapsed_ms = (time.perf_counter() - started) * 1000.
            status = (f'视觉样本：{display_query} · 向量加载：{elapsed_ms:.1f} ms' if source == 'image'
                      else f'检索词：{text} · 文本编码：{elapsed_ms:.1f} ms' + ('（缓存）' if cached else ''))
        except Exception as exc:
            vector = None
            display_query = self._query if source == 'image' else text
            status = f'{"向量加载" if source == "image" else "文本编码"}失败：{type(exc).__name__}: {exc}'
            print(f'[semantic_search] {status}', flush=True)
        with self._lock:
            if request_id == self._request_id and not self._closed:
                self._vector, self._status = vector, status
                self._query = display_query
                self._revision += 1
        self._wake.set()

    def update(self, manager):
        """Publish at most refresh_hz owned snapshots, from the pipeline thread."""
        now = time.monotonic()
        if now - self._last_update < self._interval:
            return
        instances = manager.semantic_snapshot()
        with self._lock:
            self._instances = instances
            self._revision += 1
            self.last_result = None
        self._last_update = now
        self._wake.set()

    def _queue_focus(self, client, best_only):
        if client is not None:
            with self._lock:
                self._focus_requests.append((client, best_only))
            self._wake.set()

    @staticmethod
    def _fit_camera(client, instances):
        if not instances:
            return
        points = np.concatenate([item['corners'] for item in instances])
        low, high = points.min(0), points.max(0)
        center = (low + high) * .5
        radius = max(float(np.linalg.norm(high - low)) * .5, .25)
        camera = client.camera
        # Account for narrow browser windows as well as vertical field of view.
        half_fov = min(camera.fov * .5, np.arctan(np.tan(camera.fov * .5) * max(camera.aspect, .1)))
        distance = radius / np.sin(max(half_fov, .05)) * 1.2
        with client.atomic():
            # Viser's position setter also translates look_at. Set the desired
            # target AFTER position, or repeated fits drift off the scene.
            camera.position = tuple(center + np.array([1., -1., .7]) / np.linalg.norm([1., -1., .7]) * distance)
            camera.look_at = tuple(center)
            camera.up_direction = (0., 0., 1.)

    def _run(self):
        while True:
            self._wake.wait(timeout=.1 if self._verification_active else None)
            self._wake.clear()
            with self._lock:
                if self._closed:
                    return
                state = (self._instances, self._vector, self._query, self._templates, self._status)
                include_absent = self._include_absent
                request_id = self._request_id
                revision = self._revision
                source = self._query_source
                threshold = self._image_threshold if source == 'image' else self._text_threshold
                focus, self._focus_requests = self._focus_requests, []
            try:
                self._render(*state, focus, include_absent=include_absent,
                             request_id=request_id, revision=revision, query_source=source, threshold=threshold)
            except Exception as exc:
                # A viewer failure must not kill live mapping or silently lose its thread.
                print(f'[semantic_search] display failed: {exc}', flush=True)
                self.status_text.content = html.escape(f'显示失败：{exc}')

    def _render(self, instances, vector, query, templates, status, focus, *, include_absent=None,
                request_id=None, revision=None, query_source=None, threshold=None):
        if include_absent is None:
            include_absent = self._include_absent
        eligible = [item for item in instances if include_absent or item['state'] != 'absent']
        ranked = rank_instances(eligible, vector) if vector is not None else []
        scores = {gid: score for gid, score, _ in ranked}
        query_source = self._query_source if query_source is None else query_source
        if threshold is None:
            threshold = self._image_threshold if query_source == 'image' else self._text_threshold
        result = cosine_result(ranked, query, threshold, query_source) if vector is not None else None
        if self._verification is not None and query_source == 'text':
            if query.strip():
                semantic = result
                result = self._verification.evaluate(query,
                    self._request_id if request_id is None else request_id, eligible)
                diagnostics = {row['id']: row for row in semantic['rows']} if semantic else {}
                for row in result['rows']:
                    base = diagnostics.get(row['id'], {})
                    row.update(score=base.get('score'), raw_cosine=base.get('raw_cosine'))
                result['semantic_diagnostics'] = semantic
                if not ranked:
                    ranked = [(item['id'], None, None) for item in eligible]
            else:
                self._verification.clear(request_id)
                result = None
        self._verification_active = bool(result and result.get('pending_ids'))
        if result is not None:
            result.setdefault('request_id', self._request_id if request_id is None else request_id)
            result.setdefault('complete', True)
            result.setdefault('pending_ids', [])
            result['scene_absence_supported'] = False
            result['coverage'] = dict(global_count=len(instances), scene_absence_supported=False)
        def current():
            return request_id is None or (request_id == self._request_id and
                instances is self._instances and include_absent == self._include_absent and
                (revision is None or revision == self._revision) and not self._closed)
        # Result publication is atomic with invalidation. Rendering has one
        # owner and remains outside the pipeline lock; UI is eventually
        # consistent, and a version change during rendering clears old markers.
        with self._lock:
            if not current():
                self._wake.set()
                return
            self.last_result = result
        with self._lock:
            if not current():
                self._wake.set()
                return
        self._publish(instances, scores, ranked, result, query, templates, status,
                      eligible, include_absent)
        with self._lock:
            valid = current()
        if not valid:
            with self.server.atomic():
                for item in instances:
                    self._render_instance(item, None, False, False)
                self.focus_button.disabled = True
                self.results_text.content = '查询或地图已更新，等待最新结果。'
            self._wake.set()
            return
        # Recheck versions before focusing so a slow publish cannot focus stale results.
        for client, best_only in focus:
            with self._lock:
                if not current():
                    self._wake.set()
                    break
                focus_ids = self._highlight_ids(result)
                self._fit_camera(client, [item for item in instances if not best_only or item['id'] in focus_ids])

    @staticmethod
    def _highlight_ids(result):
        if result is None:
            return set()
        return set(result.get('matched_ids', []) if result.get('method') == 'raw_cosine'
                   else result.get('accepted_ids', []))

    def _publish(self, instances, scores, ranked, result, query, templates, status,
                 eligible, include_absent):
        highlighted_ids = self._highlight_ids(result)
        ids = {item['id'] for item in instances}
        with self.server.atomic():
            for gid in self._nodes.keys() - ids:
                for handle in self._nodes.pop(gid)['handles']:
                    handle.remove()
            for item in instances:
                self._render_instance(item, scores.get(item['id']), item['id'] in highlighted_ids, result is not None)
            self.focus_button.disabled = not highlighted_ids
            self.status_text.content = html.escape(status)
            description = f'全局实例：{len(instances)}'
            if query:
                description += f'\n\n查询：{html.escape(query)}'
                if result is not None and result.get('query_source') == 'image':
                    description += ' · 预定义视觉向量'
                else:
                    description += f' · 模板：{"开启" if templates else "关闭"}'
            if result is not None:
                description += (f'\n\n检索范围：{len(eligible)} 个实例' +
                                ('（包含已消失历史）' if include_absent else '（排除已确认消失的历史）'))
                if result.get('method') == 'raw_cosine':
                    description += f"\n\n**相似度排序** · 有效实例 {len(result['ranked_ids'])} 个"
                    source_name = '图图' if result['query_source'] == 'image' else '文图'
                    description += (f"\n\n{source_name}检索 · 阈值 > {result['threshold']:.4f}"
                                    f" · 命中 {len(highlighted_ids)} / {len(eligible)}")
                    if not highlighted_ids:
                        description += '\n\n当前检索范围内无实例超过阈值。'
                else:
                    labels = {'accepted': '可信匹配', 'uncertain': '不确定', 'not_found': '当前地图未找到'}
                    description += f"\n\n**{labels[result['status']]}** · 可信匹配 {len(result['accepted_ids'])} 个"
                description += '\n\n' + html.escape(result['reason'])
                if result.get('pending_ids'):
                    description += f"\n\n正在核验 {len(result['pending_ids'])} 个实例；已完成结果逐项显示。"
                description += '\n\n| 排名 | 实例 | 原始余弦 |\n|---|---|---|'
                for index, (gid, score, ref) in enumerate(ranked, 1):
                    value = 'N/A' if score is None else f'{score:.4f}'
                    marker = '★ ' if gid in highlighted_ids else ''
                    description += f'\n| {marker}{index} | G{gid} | {value} |'
                if not any(score is not None for _, score, _ in ranked):
                    description += '\n\n暂无具有有效语义向量的全局实例。'
            self.results_text.content = description

        for client_id, client in self.server.get_clients().items():
            if instances and client_id not in self._framed_clients:
                self._fit_camera(client, instances)
                self._framed_clients.add(client_id)

    def _render_instance(self, item, score, winner, queried):
        gid = item['id']
        prefix = f'/globals/G{gid}'
        color = PALETTE[gid % len(PALETTE)]
        # Highlight every threshold match; preserve reference RGB.
        box_color = np.asarray((255, 210, 0) if winner else
                               ((110, 110, 110) if item['state'] == 'absent' else (80, 140, 210)), dtype=np.uint8)
        points, rgb, corners = item['points'], item['rgb'], item['corners']
        label = f'{"★ " if winner else ""}G{gid}'
        if queried:
            label += '  N/A' if score is None else f'  {score:.4f}'
        label += f"  [{item['state']}]"
        old = self._nodes.get(gid)
        if old is None:
            point_handle = self.server.scene.add_point_cloud(
                prefix + '/points', points=points, colors=rgb if rgb is not None else color,
                point_size=self.point_size, precision='float32', point_shading='flat')
            box_handle = self.server.scene.add_line_segments(
                prefix + '/box', points=corners[np.asarray(BOX_EDGES)], colors=box_color,
                thickness=5. if winner else 2., thickness_units='screen')
            position = corners.mean(0)
            position[2] = corners[:, 2].max() + .08
            label_handle = self.server.scene.add_label(
                prefix + '/score', text=label, position=tuple(position),
                font_screen_scale=1.4 if winner else 1., anchor='bottom-center')
            self._nodes[gid] = dict(handles=(point_handle, box_handle, label_handle), item=item)
            return
        point_handle, box_handle, label_handle = old['handles']
        previous = old['item']
        if not np.array_equal(points, previous['points']):
            point_handle.points = points
        if not np.array_equal(rgb, previous['rgb']):
            point_handle.colors = rgb if rgb is not None else color
        if not np.array_equal(corners, previous['corners']):
            box_handle.points = corners[np.asarray(BOX_EDGES)]
            position = corners.mean(0)
            position[2] = corners[:, 2].max() + .08
            label_handle.position = tuple(position)
        # Viser suppresses unchanged property updates; preserve scene and camera.
        box_handle.colors = box_color
        box_handle.thickness = 5. if winner else 2.
        label_handle.text = label
        label_handle.font_screen_scale = 1.4 if winner else 1.
        old['item'] = item

    def close(self):
        with self._lock:
            self._closed = True
        self._wake.set()
        if self.annotation is not None:
            self.annotation.close()
        if self._verification is not None:
            self._verification.close()
        self._worker.join(timeout=5.)
        self.server.stop()
