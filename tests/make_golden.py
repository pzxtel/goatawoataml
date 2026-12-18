"""Regenerate the phone-port fixtures with uv run python -m tests.make_golden."""

import json
from pathlib import Path

import numpy as np

from goata.laws import RULES_VERSION, score_walk
from tests.synth import synth_walk

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"


def main():
    cases = {
        "goata_front": synth_walk(yaw_deg=0),
        "woata_front": synth_walk(
            yaw_deg=0, toe_out_deg=25, step_width=0.30, valgus_deg=12,
            shoulder_tilt_deg=9, head_bob=0.06,
        ),
        "goata_side": synth_walk(yaw_deg=90),
        "turning": synth_walk(n_steps=16, yaw_deg=0, turn_to_yaw=90),
    }
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for case, track in cases.items():
        scores = score_walk(track)
        expected = {
            "rules_version": RULES_VERSION,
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
        json_text = json.dumps(expected, indent=2, allow_nan=False) + "\n"
        (GOLDEN_DIR / f"{case}.json").write_text(json_text, encoding="utf-8", newline="\n")
        np.savez_compressed(
            GOLDEN_DIR / f"{case}.npz",
            t=track.t,
            world=track.world,
            image=track.image,
            visibility=track.visibility,
        )


if __name__ == "__main__":
    main()
