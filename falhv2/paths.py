"""Deployment paths shared by editable checkouts and installed wheels."""

from __future__ import annotations

import os
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE_DIR.parent
PACKAGED_CONFIGS = PACKAGE_DIR / "resources" / "configs"


def runtime_root() -> Path:
    """Keep writable maps/outputs out of site-packages for wheel deployments."""
    if os.environ.get("FALHV2_HOME"):
        return Path(os.environ["FALHV2_HOME"]).expanduser().resolve()
    if (SOURCE_ROOT / "configs" / "falhv2.yaml").is_file():
        return SOURCE_ROOT
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (data_home / "falhv2").expanduser().resolve()


def config_path(relative: str) -> Path:
    preferred = runtime_root() / "configs" / relative
    return preferred if preferred.is_file() else PACKAGED_CONFIGS / relative


def resolve_path(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    preferred = (runtime_root() / path).resolve()
    if preferred.exists() or path.parts[:1] != ("configs",):
        return preferred
    packaged = PACKAGED_CONFIGS.joinpath(*path.parts[1:])
    return packaged if packaged.exists() else preferred
