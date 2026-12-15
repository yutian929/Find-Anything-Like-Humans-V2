"""Own lazily initialized TextRegion models for image and text inference."""

import logging
from threading import Lock


class EncoderSession:
    def __init__(self, options, detail_options=None, *, prepare_queries=False):
        self.options = options
        self.detail_options = detail_options
        self._encoder = None
        self._detail_encoder = None
        self._lock = Lock()
        self.prepare_queries = prepare_queries
        self._text_lock = Lock()

    @staticmethod
    def _create_encoder(cfg):
        from .encoder import SemanticEncoder

        return SemanticEncoder(cfg.model, device=cfg.device, dtype=cfg.dtype,
                               resize_method=cfg.resize_method, scale=cfg.scale,
                               mask_sampling=cfg.mask_sampling, pooling=cfg.pooling)

    def _load(self):
        if self._encoder is None:
            self._encoder = self._create_encoder(self.options)
        return self._encoder

    def warmup(self, rgb):
        """Exercise the same image encoders and lock used by live inference."""
        import numpy as np

        height, width = rgb.shape[:2]
        masks = np.zeros((1, height, width), dtype=bool)
        masks[:, height // 4:3 * height // 4, width // 4:3 * width // 4] = True
        self.encode(rgb, masks)
        if self.detail_options is not None and self.detail_options.enabled:
            self.encode_detail(rgb, masks)
        if self.prepare_queries:
            # Already running on the startup pool. The HF tokenizer's initial
            # vocabulary load can stall the GIL for seconds on the Orin.
            try:
                with self._text_lock:
                    self._encoder.prepare_tokenizer()
            except Exception:
                logging.getLogger(__name__).warning(
                    "Tokenizer preload failed. Will retry at query time.", exc_info=True)

    def encode(self, rgb, masks):
        with self._lock:
            return self._load().encode(rgb, masks)

    def encode_crops(self, crops):
        # Share the vision tower with mapping. Never run concurrent forwards.
        with self._lock:
            return self._load().encode_crops(crops)

    def encode_text(self, texts):
        if not self.prepare_queries:
            with self._lock:
                return self._load().encode_text(texts)
        # B/256 uses separate, read-only text and vision towers. Share the
        # initialization lock only until the session owns a complete encoder.
        with self._text_lock:
            encoder = self._encoder
            if encoder is None:
                with self._lock:
                    encoder = self._load()
            return encoder.encode_text(texts)

    def _load_detail(self):
        if self._detail_encoder is None:
            cfg = self.detail_options
            if cfg is None or not cfg.enabled:
                raise ValueError("The secondary text retrieval model is disabled")
            self._detail_encoder = self._create_encoder(cfg)
        return self._detail_encoder

    def encode_detail(self, rgb, masks):
        with self._lock:
            return self._load_detail().encode(rgb, masks)

    def encode_detail_text(self, texts):
        with self._lock:
            return self._load_detail().encode_text(texts)
