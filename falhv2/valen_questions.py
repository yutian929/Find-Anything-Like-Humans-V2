"""Question templates shared by production clients and the offline dataset."""
from typing import Any


def inspect_questions(target: str) -> list[dict[str, Any]]:
    levels = [
        {"label": str(i), "description": desc}
        for i, desc in enumerate(["Absent or unrecognizable", "Partially visible", "Clearly recognizable"])
    ]
    return [
        {
            "name": "present",
            "type": "predicate",
            "instructions": f"Search request: {target}\nThe requested object is visible in the image.",
        },
        {
            "name": "visibility",
            "type": "score",
            "levels": levels,
            "instructions": f"Search request: {target}\nHow clearly is the requested object visible?",
        },
        {
            "name": "region",
            "type": "bbox",
            "image": 0,
            "instructions": f"Locate the object described in this request: {target}",
        },
    ]


def verify_questions(target: str) -> list[dict[str, Any]]:
    choices = [
        {"value": "match", "description": "The requested object is clearly visible."},
        {"value": "other", "description": "It shows something else."},
        {"value": "uncertain", "description": "Too ambiguous to identify."},
    ]
    return [
        {
            "name": "identity",
            "type": "choice",
            "choices": choices,
            "instructions": f"Search request: {target}\nWhich answer describes this crop?",
        }
    ]
