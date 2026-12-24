"""Synchronous anchor patrol and a read-only view of the latest HTTP run."""
from __future__ import annotations

from datetime import datetime
import logging
from threading import Lock

from falhv2.capabilities.patrol import patrol_anchors

PATROL_PATH = "/v1/patrol-anchors"
_BOOL_FIELDS = {"dry_run", "return_home", "retry_aborted"}
_FIELDS = _BOOL_FIELDS | {"mode", "timeout_s"}
_LOG = logging.getLogger(__name__)


def unique_fields(pairs):
    # A second dry_run must never silently override the caller's first value.
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return data


def _arguments(data):
    if not isinstance(data, dict) or data.keys() - _FIELDS:
        raise ValueError("Expected a JSON object with supported patrol parameters")
    if data.get("mode") not in ("all", "pending"):
        raise ValueError("mode must be all or pending")
    for key in _BOOL_FIELDS:
        if key in data and type(data[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if "timeout_s" in data:
        value = data["timeout_s"]
        if type(value) not in (int, float) or not 0 < value <= 3600:
            raise ValueError("timeout_s must be in (0, 3600]")
    return dict(pending=data["mode"] == "pending", dry_run=data.get("dry_run", True),
                return_home=data.get("return_home", False), retry_aborted=data.get("retry_aborted", True),
                timeout_s=data.get("timeout_s"))


def _response(report):
    if report["success"]:
        return 200, report
    if report["status"] == "busy":
        return 429, report
    if report.get("reason") == "invalid_state":
        return 409, report
    if report.get("reason") == "unavailable":
        return 503, report
    if report.get("reason") == "backend_error":
        # The adapter exception may contain a full ROS traceback.
        _LOG.error("Patrol backend failed: %s", report["error"])
        return 502, dict(report, error="Patrol backend failed")
    return 502, dict(report, error=report.get("error", report["status"]))


class PatrolAPI:
    def __init__(self, registry):
        self.registry = registry
        self._lock = Lock()
        self._state = {"status": "idle"}

    def get(self):
        with self._lock:
            return self._state

    def post(self, data):
        try:
            args = _arguments(data)
        except ValueError as exc:
            return 400, {"error": str(exc)}

        execute = not args["dry_run"]
        if execute:
            started = datetime.now().astimezone().isoformat(timespec="milliseconds")
            running = dict(status="running", started_at=started, mode=data["mode"],
                           return_home=args["return_home"], dry_run=False, refreshed=0)
            with self._lock:
                if self._state["status"] == "running":
                    return 429, {"status": "busy", "error": "Another anchor patrol is running"}
                self._state = running

            def progress(fields):
                with self._lock:
                    self._state = {**running, **fields}

            args["on_progress"] = progress

        try:
            code, result = _response(patrol_anchors(self.registry, **args))
        except Exception:
            _LOG.exception("Anchor patrol failed")
            code, result = 500, {"status": "error", "success": False, "error": "Internal patrol error"}
        if execute:
            result = dict(result, started_at=started)
            with self._lock:
                self._state = result
        return code, result
