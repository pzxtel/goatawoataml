import json
from uuid import UUID

import numpy as np
import pytest

from goata.laws import RULES_VERSION, rule_labels, score_walk
from goata.record import (
    META_KEYS,
    iter_metas,
    link_video,
    load_record,
    new_record,
    save_meta,
    save_record,
    video_for,
)
from goata.track import Track
from tests.synth import synth_walk


def test_roundtrip(tmp_path):
    track = synth_walk()
    track.t += 1234.56789
    track.world[0, 0] = np.nan
    track.image[0, 0] = np.nan
    track.visibility[0, 0] = np.nan
    rec = new_record(track, score_walk(track), "recorded", "auto")

    save_record(rec, tmp_path)
    back = load_record(tmp_path, rec.id)

    assert back.id == rec.id == UUID(rec.id, version=4).hex
    assert back.meta == rec.meta
    assert back.track.t.dtype == np.float64
    with np.load(tmp_path / f"{rec.id}.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"world", "image", "visibility", "t", "aspect", "roll"}
        for name in arrays.files:
            assert np.issubdtype(arrays[name].dtype, np.number)
            np.testing.assert_array_equal(getattr(back.track, name), getattr(track, name))


def test_shape_and_tilt_survive_saving(tmp_path):
    track = synth_walk(aspect=9 / 16, roll_deg=10)
    rec = new_record(track, score_walk(track), "recorded", "auto")
    save_record(rec, tmp_path)

    back = load_record(tmp_path, rec.id).track

    assert back.aspect == 9 / 16
    assert back.roll.dtype == np.float32
    np.testing.assert_allclose(back.roll, np.radians(10), atol=1e-7)
    with np.load(tmp_path / f"{rec.id}.npz") as arrays:
        assert arrays["aspect"].shape == (1,) and arrays["aspect"].dtype == np.float64
    assert json.loads((tmp_path / f"{rec.id}.json").read_text()).keys() == META_KEYS


def test_older_record_has_no_picture_shape():
    arrays = synth_walk().to_arrays()
    del arrays["aspect"], arrays["roll"]

    track = Track.from_arrays(arrays)

    assert np.isnan(track.aspect)
    assert track.roll.dtype == np.float32
    assert len(track.roll) == len(track) and (track.roll == 0).all()


def test_shape_without_tilt_is_damaged():
    arrays = synth_walk().to_arrays()
    del arrays["roll"]

    with pytest.raises(KeyError):
        Track.from_arrays(arrays)


def test_meta_has_exactly_the_spec_keys():
    track = synth_walk()
    scores = score_walk(track)
    rec = new_record(track, scores, "live", "auto")

    assert set(rec.meta) == META_KEYS == {
        "id", "fps", "duration_s", "n_contacts", "views_seen", "source", "trust",
        "group", "rules_version", "laws", "overall", "overall_laws", "labels",
    }
    assert rec.meta["id"] == rec.id
    assert rec.meta["source"] == "live"
    assert rec.meta["trust"] == "auto"
    assert rec.meta["group"] == ""
    assert rec.meta["rules_version"] == RULES_VERSION
    assert rec.meta["fps"] == track.fps
    assert rec.meta["duration_s"] == track.duration
    assert rec.meta["n_contacts"] == scores.n_contacts
    assert rec.meta["views_seen"] == scores.views_seen
    assert rec.meta["overall"] == scores.overall
    assert rec.meta["overall_laws"] == scores.overall_laws
    assert set(rec.meta["laws"]) == set(scores.laws)
    for name, result in scores.laws.items():
        assert rec.meta["laws"][name] == {
            "measurement": result.measurement, "score": result.score, "reason": result.reason,
        }


def test_missing_numbers_are_json_null(tmp_path):
    track = synth_walk().slice(0, 1)
    scores = score_walk(track)
    scores.laws["head_control"].measurement = np.float32("nan")
    scores.laws["head_control"].score = np.float32("nan")
    scores.overall = float("nan")
    rec = new_record(track, scores, "recorded", "trusted")

    save_record(rec, tmp_path)
    raw = (tmp_path / f"{rec.id}.json").read_text(encoding="utf-8")

    assert rec.meta["fps"] is None
    assert rec.meta["overall"] is None
    assert rec.meta["laws"]["head_control"]["measurement"] is None
    assert rec.meta["laws"]["head_control"]["score"] is None
    assert json.loads(raw) == rec.meta


def test_labels_by_trust():
    track = synth_walk()
    scores = score_walk(track)

    assert new_record(track, scores, "recorded", "auto").meta["labels"] == rule_labels(scores)
    for trust in ("trusted", "corrected"):
        meta = new_record(track, scores, "recorded", trust, "p01").meta
        assert meta["labels"] == {"laws": {}, "overall": None}
        assert meta["group"] == "p01"


def test_save_meta_preserves_skeleton(tmp_path):
    track = synth_walk()
    rec = new_record(track, score_walk(track), "recorded", "trusted", "p01")
    save_record(rec, tmp_path)
    skeleton_path = tmp_path / f"{rec.id}.npz"
    original = skeleton_path.read_bytes()

    rec.meta["labels"]["overall"] = "goata"
    save_meta(rec, tmp_path)

    assert skeleton_path.read_bytes() == original
    assert list(iter_metas(tmp_path)) == [rec.meta]


def test_video_links_stay_private(tmp_path):
    dataset, private = tmp_path / "dataset", tmp_path / "private"
    track = synth_walk()
    scores = score_walk(track)
    first = new_record(track, scores, "recorded", "trusted", "p01")
    second = new_record(track, scores, "recorded", "trusted", "p01")
    first_video = tmp_path / "walk.MOV"
    second_video = tmp_path / "other.MOV"
    assert video_for(private, first.id) is None

    save_record(first, dataset)
    save_record(second, dataset)
    link_video(private, first.id, first_video)
    link_video(private, second.id, second_video)

    assert first.id != second.id
    assert video_for(private, first.id) == first_video.resolve()
    assert video_for(private, second.id) == second_video.resolve()
    assert video_for(private, "missing") is None
    assert json.loads((private / "videos.json").read_text(encoding="utf-8")) == {
        first.id: str(first_video.resolve()), second.id: str(second_video.resolve()),
    }
    for rec in (first, second):
        raw = (dataset / f"{rec.id}.json").read_text(encoding="utf-8")
        assert first_video.name not in raw
        assert second_video.name not in raw
