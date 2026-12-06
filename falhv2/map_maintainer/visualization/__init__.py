"""Visualization and editor tools; GPU dependencies load on demand."""

__all__ = ["RerunVisualizer"]


def __getattr__(name):
    if name == "RerunVisualizer":
        from .rerun_visualizer import RerunVisualizer
        return RerunVisualizer
    raise AttributeError(name)
