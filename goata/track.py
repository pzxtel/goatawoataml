"""MediaPipe Pose landmarks and time-aligned skeleton tracks."""

from dataclasses import dataclass

import numpy as np

N_LANDMARKS = 33
NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX = 31, 32

# World coordinates are hip-centred, with x right, y down and z away.
UP = np.array([0.0, -1.0, 0.0])


@dataclass
class Track:
    t: np.ndarray  # (F,) timestamps in seconds
    world: np.ndarray  # (F, 33, 3) metres
    image: np.ndarray  # (F, 33, 2) normalized coordinates
    visibility: np.ndarray  # (F, 33)
    aspect: float  # picture width / height once upright, NaN if unknown
    roll: np.ndarray  # (F,) camera roll in radians, 0 when level

    def __len__(self) -> int:
        return len(self.t)

    @property
    def fps(self) -> float:
        return float(np.median(1 / np.diff(self.t))) if len(self) > 1 else np.nan

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self) else 0.0

    def slice(self, start: int, stop: int) -> "Track":
        """Select frames [start, stop), retaining original timestamps."""
        frames = slice(start, stop)
        return Track(
            self.t[frames], self.world[frames], self.image[frames], self.visibility[frames],
            self.aspect, self.roll[frames],
        )

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The arrays a record saves."""
        return {
            "t": self.t, "world": self.world, "image": self.image, "visibility": self.visibility,
            "aspect": np.array([self.aspect], np.float64), "roll": self.roll.astype(np.float32),
        }

    @classmethod
    def from_arrays(cls, arrays) -> "Track":
        t = arrays["t"]
        # Older records saved neither; a shape without its tilt is a damaged record.
        if "aspect" in arrays:
            aspect, roll = float(arrays["aspect"][0]), arrays["roll"]
        else:
            aspect, roll = np.nan, np.zeros(len(t), np.float32)
        return cls(t, arrays["world"], arrays["image"], arrays["visibility"], aspect, roll)
