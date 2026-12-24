"""Regenerate the phone-port fixtures with uv run python -m tests.make_golden."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from goata import laws
from goata.flat import step_events
from goata.pose import clean
from goata.views import VIEWS
from tests.synth import synth_raw, synth_walk

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"


def law_table():
    """Everything the port needs from goata/laws.py."""
    constants = (
        "MIN_CONTACTS", "MIN_CONTACTS_PER_FOOT", "MIN_FRAME_LAW_SECONDS", "MIN_VIEW_SECONDS",
        "MIN_OVERALL_LAWS", "MIN_FPS", "LAW_GOATA_SCORE", "OVERALL_GOATA_SCORE",
        "OVERALL_WOATA_SCORE",
    )
    return {
        "rules_version": laws.RULES_VERSION,
        "views": list(VIEWS),
        **{name.lower(): getattr(laws, name) for name in constants},
        "laws": [
            {
                "name": law.name,
                "label": law.label,
                "goata_at": law.goata_at,
                "woata_at": law.woata_at,
                "views": list(law.views),
                "step_based": law.step_based,
                "experimental": law.experimental,
                "unit": law.unit,
                "missing_reason": law.missing_reason,
                "weight": law.weight,
                "two_sided": law.two_sided,
                "flat": law.flat,
            }
            for law in laws.LAWS
        ],
    }


def expected_scores(track):
    scores = laws.score_walk(track)
    return {
        "laws": {
            name: {
                "measurement": result.measurement,
                "score": result.score,
                "reason": result.reason,
            }
            for name, result in scores.laws.items()
        },
        "overall": scores.overall,
    }


def expected_events(track):
    # Detect in float64, as score_walk does.
    track = replace(track, world=track.world.astype(float))
    events = step_events(track)
    return {
        key: [[c.frame, c.foot] for c in getattr(events, key)]
        for key in ("contacts", "toe_offs")
    }


def write_json(name, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    (GOLDEN_DIR / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


def write_track(name, track):
    # Uncompressed, because the Swift reader has no zlib.
    np.savez(GOLDEN_DIR / f"{name}.npz", **track.to_arrays())


def main():
    cases = {
        "goata_front": synth_walk(yaw_deg=0, knee_forward=0.06, knee_out_deg=5),
        "woata_front": synth_walk(
            yaw_deg=0, toe_out_deg=25, step_width=0.30, valgus_deg=12,
            shoulder_tilt_deg=9, head_bob=0.06, knee_forward=0.06, ankle_collapse=0.08,
        ),
        "goata_side": synth_walk(yaw_deg=90, knee_forward=0.06, knee_out_deg=5),
        "turning": synth_walk(
            n_steps=16, yaw_deg=0, turn_to_yaw=90, trunk_lean_deg=-2, knee_forward=0.06,
            knee_out_deg=5, ankle_collapse=0.03,
        ),
        "rolled_back": synth_walk(
            yaw_deg=180, knee_forward=0.06, valgus_deg=3, aspect=9 / 16, roll_deg=8,
        ),
        "on_the_spot": synth_walk(growth=0),
    }
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    write_json("laws", law_table())
    for case, track in cases.items():
        write_json(case, {
            "rules_version": laws.RULES_VERSION,
            **expected_scores(track),
            **expected_events(track),
        })
        write_track(case, track)
    for case in ("noisy", "short_gap", "long_gap", "dup_vfr", "low_fps", "hidden_feet"):
        raw = synth_raw(case)
        write_track(f"raw_{case}", raw)
        times = np.unique(raw.t)  # clean() indexes the sorted, de-duplicated frames
        pieces = []
        for k, piece in enumerate(clean(raw)):
            write_track(f"raw_{case}_piece{k}", piece)
            start = int(np.searchsorted(times, piece.t[0]))
            pieces.append({
                "start": start,
                "stop": start + len(piece),
                **expected_events(piece),
                **expected_scores(piece),
            })
        write_json(f"raw_{case}", {"rules_version": laws.RULES_VERSION, "pieces": pieces})


if __name__ == "__main__":
    main()
