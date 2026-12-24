"""Bring walks saved under older rules up to date from their skeletons."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from goata.laws import LAWS, RULES_VERSION, score_walk
from goata.record import load_record, new_record, save_meta


@dataclass
class Rescored:
    updated: int
    current: int
    relabel: int  # hand-labelled walks that lost a label for a law that no longer exists
    failures: list[str]  # "<id>: <reason>"


def _version(meta: dict) -> int:
    return int(meta.get("rules_version") or 0)


def rules_problem(metas: Iterable[dict], dataset: Path) -> str | None:
    versions = [_version(meta) for meta in metas]
    newer = sum(version > int(RULES_VERSION) for version in versions)
    count = newer or sum(version < int(RULES_VERSION) for version in versions)
    if not count:
        return None
    walks = "1 walk was" if count == 1 else f"{count} walks were"
    if newer:
        return f"{walks} scored with newer rules than this tool ({RULES_VERSION}). Update the tool."
    target = "" if dataset == Path("dataset") else f' "{dataset}"'
    return f"{walks} scored with older rules. Run: uv run goata rescore{target}"


def _rescore_walk(dataset: Path, rec_id: str) -> bool:
    """Rewrite one outdated walk. True if a hand label had to be dropped."""
    old = load_record(dataset, rec_id)
    meta = old.meta
    # Saving goes by ID, so a copied file would overwrite the walk it came from.
    if meta["id"] != rec_id:
        raise ValueError("the id inside does not match the file name; rename or delete the file")
    rec = new_record(old.track, score_walk(old.track), meta["source"], meta["trust"], meta["group"])
    rec.id = rec.meta["id"] = rec_id
    dropped = False
    if meta["trust"] != "auto":
        names = {law.name for law in LAWS}
        labels = meta["labels"]
        kept = {name: label for name, label in labels["laws"].items() if name in names}
        dropped = len(kept) < len(labels["laws"])
        rec.meta["labels"] = {**labels, "laws": kept}
    save_meta(rec, dataset)
    return dropped


def rescore(dataset: Path) -> Rescored:
    if not dataset.is_dir():
        raise ValueError(f"No dataset folder at {dataset}")
    result = Rescored(0, 0, 0, [])
    walks = []
    # Read every version before writing: one newer walk means nothing may change.
    # A damaged walk raises almost any type, and must never stop the rest.
    for path in sorted(dataset.glob("*.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            walks.append((path.stem, _version(meta), meta))
        except Exception as error:
            result.failures.append(f"{path.stem}: {type(error).__name__}: {error}")
    if any(version > int(RULES_VERSION) for _, version, _ in walks):
        raise ValueError(rules_problem([meta for *_, meta in walks], dataset))

    for rec_id, version, _ in walks:
        if version == int(RULES_VERSION):
            result.current += 1
            continue
        try:
            result.relabel += _rescore_walk(dataset, rec_id)
            result.updated += 1
        except Exception as error:
            result.failures.append(f"{rec_id}: {type(error).__name__}: {error}")
    return result
