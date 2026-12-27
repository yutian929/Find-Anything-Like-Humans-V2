"""Evidence gates shared by text and image requests."""

from base64 import b64decode
from io import BytesIO

from PIL import Image


def live_rgb(result):
    """Use the very exposure that L4 scored. A second capture could be a different frame."""
    if result.get("image_type") != "rgb" or not result.get("image_base64"):
        return None
    with Image.open(BytesIO(b64decode(result["image_base64"], validate=True))) as image:
        return image.convert("RGB")


def verdict(checks, live):
    if not live:
        return "no_live"
    if not checks:
        return "category_confirmed"
    if any(c["verdict"] == "no" for c in checks):
        return "conflict"
    return "unresolved" if any(c["verdict"] != "yes" for c in checks) else "constraints_confirmed"


def conservative_checks(data, steps, at, plan):
    # Do not treat a VLM assertion as a verified spatial relation without a grounded reference.
    refs = {}
    for r in steps:
        if r["tool"] == "visual-search" and r["args"]["only_views"]:
            for m in r["result"]["candidates"]:
                if at and all(m[key] == at[key] for key in ("station", "yaw", "frame")):
                    refs[r["args"]["query"]] = m
    for j, rel in enumerate(plan["relations"], len(plan["attributes"])):
        c = data["checks"][j]
        reason = None
        anchor = refs.get(rel["reference"])
        if any(term in rel["relation"].lower().split() for term in ("left", "right")):
            reason = "未指定观察者方向"
        elif not anchor or not anchor["xyz"] or not at["xyz"]:
            reason = "缺少同一视角下参照物的有效三维定位"
        if reason:
            c.update(vlm=c["verdict"], verdict="unknown", note=reason)
