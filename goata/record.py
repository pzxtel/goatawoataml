"""Skeleton-only walk records and a separate private video index."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np

from goata.laws import RULES_VERSION, WalkScores, rule_labels
from goata.track import Track

META_KEYS = {
    "id", "fps", "duration_s", "n_contacts", "views_seen", "source", "trust",
    "group", "rules_version", "laws", "overall", "overall_laws", "labels",
}


@dataclass
class WalkRecord:
    id: str
    track: Track
    meta: dict


def _finite_number(value: float | None) -> float | None:
    return float(value) if value is not None and isfinite(value) else None


def new_record(
    track: Track, scores: WalkScores, source: str, trust: str, group: str = "",
) -> WalkRecord:
    rec_id = uuid4().hex
    return WalkRecord(rec_id, track, {
        "id": rec_id,
        "fps": _finite_number(track.fps),
        "duration_s": _finite_number(track.duration),
        "n_contacts": int(scores.n_contacts),
        "views_seen": list(scores.views_seen),
        "source": source,
        "trust": trust,
        "group": group,
        "rules_version": RULES_VERSION,
        "laws": {
            name: {
                "measurement": _finite_number(result.measurement),
                "score": _finite_number(result.score),
                "reason": result.reason,
            }
            for name, result in scores.laws.items()
        },
        "overall": _finite_number(scores.overall),
        "overall_laws": list(scores.overall_laws),
        "labels": rule_labels(scores) if trust == "auto" else {"laws": {}, "overall": None},
    })


def _write_json(path: Path, data: dict) -> None:
    payload = json.dumps(data, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_record(rec: WalkRecord, dataset: Path) -> None:
    dataset.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dataset / f"{rec.id}.npz",
        allow_pickle=False,
        world=rec.track.world,
        image=rec.track.image,
        visibility=rec.track.visibility,
        t=rec.track.t,
    )
    save_meta(rec, dataset)


def save_meta(rec: WalkRecord, dataset: Path) -> None:
    if rec.meta.keys() != META_KEYS:
        raise ValueError("Walk record metadata does not match the dataset format")
    _write_json(dataset / f"{rec.id}.json", rec.meta)


def load_record(dataset: Path, rec_id: str) -> WalkRecord:
    meta = _read_json(dataset / f"{rec_id}.json")
    with np.load(dataset / f"{rec_id}.npz", allow_pickle=False) as arrays:
        track = Track(
            t=arrays["t"], world=arrays["world"], image=arrays["image"],
            visibility=arrays["visibility"],
        )
    return WalkRecord(rec_id, track, meta)


def iter_metas(dataset: Path) -> Iterator[dict]:
    for path in sorted(dataset.glob("*.json")):
        yield _read_json(path)


def _read_video_index(private: Path) -> dict:
    try:
        return _read_json(private / "videos.json")
    except FileNotFoundError:
        return {}


def link_video(private: Path, rec_id: str, video: Path) -> None:
    videos = _read_video_index(private)
    videos[rec_id] = str(video.resolve())
    _write_json(private / "videos.json", videos)


def video_for(private: Path, rec_id: str) -> Path | None:
    video = _read_video_index(private).get(rec_id)
    return Path(video) if video is not None else None
