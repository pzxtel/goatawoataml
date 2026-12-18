"""Analyze continuous stretches of tracked gait and format their scores."""

import os
import re
from json import JSONDecodeError
from pathlib import Path

from goata.laws import LAWS, score_walk
from goata.pose import clean, ensure_model, extract_raw
from goata.record import WalkRecord, link_video, new_record, save_record


def _resolved_path(path: Path) -> Path:
    if os.name == "nt":
        path = path.absolute()
        # Win32 aliases extended drive paths and trailing dots before creation.
        extended = "\\\\?\\"
        if path.drive.upper().startswith(extended + "UNC\\"):
            path = Path("\\\\" + str(path)[8:])
        elif path.drive.startswith(extended) and path.drive.endswith(":"):
            path = Path(str(path)[4:])
        parts = [part.rstrip(" .") or part for part in path.parts[1:]]
        path = Path(path.anchor, *parts)
    return path.resolve()


def validate_models_dir(models_dir: Path, dataset: Path) -> None:
    """Keep pose weights, trained models and reports out of walk records."""
    if _resolved_path(models_dir).is_relative_to(_resolved_path(dataset)):
        raise ValueError("--models must be outside the dataset directory")


def analyze_video(
    video: Path,
    dataset: Path,
    private: Path,
    models_dir: Path,
    source: str = "recorded",
    trusted: bool = False,
    group: str = "",
) -> list[WalkRecord]:
    if source not in ("recorded", "live"):
        raise ValueError("source must be recorded or live")
    if trusted and not group.strip():
        raise ValueError("--trusted needs --group")
    if group and not re.fullmatch(r"[A-Za-z0-9_-]+", group):
        raise ValueError("--group must use only letters, digits, hyphens and underscores")
    if trusted:
        dataset = _resolved_path(dataset)
        private = _resolved_path(private)
        if private.is_relative_to(dataset):
            raise ValueError("--private must be outside --dataset")

    validate_models_dir(models_dir, dataset)
    if not video.is_file():
        raise FileNotFoundError(f"Video file not found: {video}")
    if _resolved_path(video).is_relative_to(_resolved_path(dataset)):
        raise ValueError(f"Keep source videos outside the dataset directory: {video}")

    trust = "trusted" if trusted else "auto"
    model = ensure_model(models_dir)
    try:
        raw = extract_raw(video, model)
    except RuntimeError as error:
        raise ValueError(f"Pose extraction failed for {video.name} with {model}: {error}") from error
    records = []
    for track in clean(raw):
        rec = new_record(track, score_walk(track), source, trust, group)
        try:
            save_record(rec, dataset)
            if trusted:
                try:
                    link_video(private, rec.id, video)
                except (JSONDecodeError, TypeError) as error:
                    raise ValueError(f"Invalid video index in {private / 'videos.json'}") from error
        except (OSError, ValueError):
            if dataset.is_dir():
                for suffix in (".json", ".npz"):
                    (dataset / f"{rec.id}{suffix}").unlink(missing_ok=True)
            raise
        records.append(rec)
    return records


def format_readout(rec: WalkRecord) -> str:
    meta = rec.meta
    views = ", ".join(meta["views_seen"]) or "none"
    lines = [f"Walk {rec.id[:8]} · {meta['n_contacts']} steps · views: {views}"]
    for law in LAWS:
        result = meta["laws"][law.name]
        score = result["score"]
        if score is None:
            lines.append(f"  {law.label:<20}  —   can't tell ({result['reason']})")
        else:
            lines.append(f"  {law.label:<20}{score:>z3.0f}")
    overall = meta["overall"]
    if overall is None:
        lines.append("  Overall               —   can't tell")
    else:
        lines.append(f"  {'Overall':<20}{overall:>z3.0f}   (from {len(meta['overall_laws'])} laws)")
    return "\n".join(lines)
