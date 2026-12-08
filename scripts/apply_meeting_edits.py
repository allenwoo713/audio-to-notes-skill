#!/usr/bin/env python3
"""Apply a Box-reviewed edit list to machine turns while preserving the original."""

import argparse
import hashlib
import json
from pathlib import Path

from meeting import atomic_text, json_text, render


def apply(turns, changes):
    result = [turn.copy() for turn in turns]
    seen = set()
    for change in changes:
        index = change["index"]
        if type(index) is not int or not 0 <= index < len(turns) or index in seen:
            raise ValueError(f"Invalid or repeated turn index: {index}")
        seen.add(index)
        row = result[index]
        if row["start"] != change["start"] or row["text"] != change["original"]:
            raise ValueError(f"Turn {index} has changed; re-read the original")
        note = change["reason"]
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"Turn {index} requires an explanation")
        new = change.get("text", row["text"])
        if not isinstance(new, str) or (row["text"] and not new.strip()):
            raise ValueError(f"Turn {index} cannot be erased")
        row["text"] = new
        if not isinstance(change.get("needs_review", False), bool):
            raise ValueError(f"Turn {index} needs_review must be true or false")
        if change.get("needs_review"):
            row["text"] += "〔待回听〕"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=Path, required=True)
    parser.add_argument("--edits", type=Path, required=True)
    args = parser.parse_args()
    data = args.turns.read_bytes()
    edits = json.loads(args.edits.read_text(encoding="utf-8"))
    if edits["source_sha256"] != hashlib.sha256(data).hexdigest():
        parser.error("Edit file belongs to another transcript")
    changes = edits["changes"]
    try:
        revised = apply(json.loads(data), changes)
    except (ValueError, IndexError, TypeError, KeyError) as err:
        parser.error(str(err))
    path = args.turns.parent / (
        "reviewed-" + hashlib.sha256(json_text(edits).encode()).hexdigest()[:12] + ".md"
    )
    atomic_text(path, render(revised))
    print(path)


if __name__ == "__main__":
    main()
