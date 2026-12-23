"""Runtime configuration for the instance-map plugin."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
import re

from falhv2.paths import resolve_model_path, resolve_path


RERUN_MODES = ("save", "spawn", "connect", "off")


@dataclass(frozen=True)
class TextRegionOptions:
    model: Path
    enabled: bool = True
    device: str = "cuda"
    dtype: str = "bf16"
    resize_method: str = "multi_resolution"
    scale: tuple[int, int] = (768, 512)
    mask_sampling: str = "coverage"
    every: int = 2
    pooling: str = "siglip"

    def __post_init__(self):
        if self.every < 1:
            raise ValueError("TextRegion encoding intervals must be positive")


@dataclass(frozen=True)
class RerunOptions:
    mode: str = "off"
    scene_every: int = 2
    scene_stride: int = 6
    diagnostics: bool = False
    spawn_port: int = 9876
    memory_limit: str = "75%"
    connect_url: str = "rerun+http://127.0.0.1:9876/proxy"

    def __post_init__(self):
        if self.mode not in RERUN_MODES:
            raise ValueError(f"rerun.mode must be one of {', '.join(RERUN_MODES)}")
        if self.scene_every < 1 or self.scene_stride < 1:
            raise ValueError("rerun.scene_every and rerun.scene_stride must be positive")


@dataclass(frozen=True)
class SearchOptions:
    viser_enabled: bool = False
    http_enabled: bool = False
    refresh_hz: float = 2.0
    text_threshold: float | None = None
    point_size: float = 0.008
    use_templates: bool | None = None
    include_absent: bool = False
    device: str = "cuda"
    host: str = "127.0.0.1"
    port: int = 8080
    api_port: int | None = None
    vector_api_port: int | None = None
    verify_matches: bool = True
    use_label_vectors: bool = True
    general_search: bool = False
    complete_search: bool = False
    evidence_check: bool = False
    bilingual_check: bool = False
    verify_bottle_crops: bool = False
    verify_object_crops: bool = False
    predefined_threshold: float = 0.90

    def __post_init__(self):
        if type(self.predefined_threshold) not in (int, float) or not -1 <= self.predefined_threshold <= 1:
            raise ValueError("semantic_search.predefined_threshold must be a number between -1 and 1")


@dataclass(frozen=True)
class MapDatabaseOptions:
    enabled: bool = True
    path: Path = Path("data/maps/object_map/checkpoint.sqlite3")
    checkpoint_interval_s: float = 0.5

    def __post_init__(self):
        if not isfinite(self.checkpoint_interval_s) or self.checkpoint_interval_s < 0:
            raise ValueError("map_database.checkpoint_interval_s must be finite and nonnegative")


@dataclass(frozen=True)
class ViewOptions:
    rgb: bool = True
    raw_depth: bool = True
    repaired_depth: bool = True
    yoloe: bool = True
    sam2: bool = True
    status: bool = True
    point_radius_m: float = 0.008
    jpeg_quality: int = 88
    mask_alpha: float = 0.50
    depth_colormap: str = "turbo"
    depth_range_m: tuple[float, float] = (0.1, 7.0)


@dataclass(frozen=True)
class LiveOptions:
    output_root: Path = Path("outputs/object_map")
    save_snapshot: bool = False


@dataclass(frozen=True)
class AppConfig:
    textregion: TextRegionOptions
    frontend: dict
    textregion_detail: TextRegionOptions
    tracking: dict = field(default_factory=dict)
    rerun: RerunOptions = field(default_factory=RerunOptions)
    search: SearchOptions = field(default_factory=SearchOptions)
    live: LiveOptions = field(default_factory=LiveOptions)
    map_database: MapDatabaseOptions = field(default_factory=MapDatabaseOptions)
    visualization: ViewOptions = field(default_factory=ViewOptions)
    blas_threads: int | None = None
    build_floor_patterns: bool = True
    align_revisits: bool = False

    def __post_init__(self):
        if type(self.align_revisits) is not bool:
            raise ValueError("object_map.align_revisits must be boolean")
        if type(self.build_floor_patterns) is not bool:
            raise ValueError("object_map.build_floor_patterns must be boolean")
        if self.blas_threads is not None and (type(self.blas_threads) is not int or self.blas_threads < 1):
            raise ValueError("object_map.blas_threads must be a positive integer or null")
        if self.textregion_detail.enabled and not self.textregion.enabled:
            raise ValueError("textregion_detail.enabled requires textregion.enabled")
        if (self.search.viser_enabled or self.search.http_enabled) and not self.textregion.enabled:
            raise ValueError("Live text search requires textregion.enabled")
        if self.search.http_enabled and self.search.api_port is None:
            raise ValueError("semantic_search.http_enabled requires api_port")
        if type(self.search.verify_matches) is not bool:
            raise ValueError("semantic_search.verify_matches must be boolean")
        if type(self.search.use_label_vectors) is not bool:
            raise ValueError("semantic_search.use_label_vectors must be boolean")
        if type(self.search.general_search) is not bool:
            raise ValueError("semantic_search.general_search must be boolean")
        if type(self.search.complete_search) is not bool:
            raise ValueError("semantic_search.complete_search must be boolean")
        if type(self.search.evidence_check) is not bool:
            raise ValueError("semantic_search.evidence_check must be boolean")
        if type(self.search.bilingual_check) is not bool:
            raise ValueError("semantic_search.bilingual_check must be boolean")
        if type(self.search.verify_bottle_crops) is not bool:
            raise ValueError("semantic_search.verify_bottle_crops must be boolean")
        if type(self.search.verify_object_crops) is not bool:
            raise ValueError("semantic_search.verify_object_crops must be boolean")
        port = self.search.vector_api_port
        if port is not None and (type(port) is not int or not 1 <= port <= 65535):
            raise ValueError("semantic_search.vector_api_port must be a TCP port or null")
        if not isfinite(self.search.refresh_hz) or self.search.refresh_hz <= 0:
            raise ValueError("semantic_search.refresh_hz must be positive")


def load_config(values: dict, *, models_dir=None):
    """Parse the object_map section owned by the L3 layer."""
    config = deepcopy(values)
    weights = config.pop("weights")
    frontend = config.pop("frontend")
    search = SearchOptions(**config.pop("semantic_search"))

    def weight(key):
        return resolve_model_path(weights[key], models_dir=models_dir)

    depth = frontend["depth"]
    if type(depth.get("fuse_observations", False)) is not bool:
        raise ValueError("frontend.depth.fuse_observations must be boolean")
    if not all(type(depth.get(k)) is bool for k in ("raw", "repaired")) or not (depth["raw"] or depth["repaired"]):
        raise ValueError("Enable frontend.depth.raw or frontend.depth.repaired with boolean flags")
    engines = weights.get("lingbot_depth") if depth["repaired"] else {}
    if depth["repaired"] and (not engines or any(not re.fullmatch(r"[1-9]\d*x[1-9]\d*", size) for size in engines)):
        raise ValueError("weights.lingbot_depth must map WIDTHxHEIGHT to engine paths")
    frontend["yolo"]["weights"] = weight("yoloe")
    frontend["sam2"]["model_path"] = weight("sam2")
    frontend["person"]["weights"] = weight("person")
    person = frontend["person"]
    if type(person.get("overlap_inference", False)) is not bool:
        raise ValueError("frontend.person.overlap_inference must be boolean")
    if person["enabled"]:
        padding = person.get("padding_px", 0)
        if type(padding) is not int or padding < 0:
            raise ValueError("frontend.person.padding_px must be a nonnegative integer")
        yolo = person["yolo"]
        for key in ("confidence", "fragment_confidence", "fragment_min_overlap"):
            if key in yolo and (type(yolo[key]) not in (float, int) or not 0 < yolo[key] <= 1):
                raise ValueError(f"frontend.person.yolo.{key} must be in (0, 1]")
        threshold = person["overlap_threshold"]
        if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
            raise ValueError("frontend.person.overlap_threshold must be in [0, 1]")
    depth["lingbot_engines"] = {
        size: resolve_model_path(engine, models_dir=models_dir) for size, engine in engines.items()
    }

    for key in ("textregion", "textregion_detail"):
        options = config[key]
        options["model"] = Path(weight(key))
        options["scale"] = tuple(options["scale"])
        config[key] = TextRegionOptions(**options)

    database = config["map_database"]
    database["path"] = resolve_path(database["path"])
    config["map_database"] = MapDatabaseOptions(**database)

    live = config["live"]
    live["output_root"] = resolve_path(live["output_root"])
    config["live"] = LiveOptions(**live)
    config["rerun"] = RerunOptions(**config["rerun"])
    config["visualization"] = ViewOptions(**config["visualization"])
    return AppConfig(frontend=frontend, search=search, **config)
