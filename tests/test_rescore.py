import json
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from goata.laws import score_walk
from goata.record import load_record, new_record, save_record
from goata.rescore import Rescored, rescore, rules_problem
from tests.synth import synth_walk

OLD_NAMES = ("iabh", "tail_back", "knee_tracking")


def make_old(dataset: Path, rec_id: str, **changes) -> dict:
    """Turn a saved current walk into one shaped like rules version 2 saved it."""
    path = dataset / f"{rec_id}.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["rules_version"] = "2"
    del meta["laws"]["knee_vs_foot"]
    for name in OLD_NAMES:
        meta["laws"][name] = {"measurement": 1.0, "score": 10.0, "reason": None}
        meta["labels"]["laws"][name] = "woata"
    meta.update(changes)
    path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def save_walk(dataset: Path, trust: str = "auto", group: str = "", source: str = "recorded"):
    track = synth_walk()
    rec = new_record(track, score_walk(track), source, trust, group)
    save_record(rec, dataset)
    return rec


def files(dataset: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in dataset.iterdir()}


def test_auto_walk_gets_fresh_scores_and_labels(tmp_path):
    rec = save_walk(tmp_path, source="live")
    make_old(tmp_path, rec.id, overall=1.0)
    skeleton = (tmp_path / f"{rec.id}.npz").read_bytes()

    assert rescore(tmp_path) == Rescored(updated=1, current=0, relabel=0, failures=[])

    track = load_record(tmp_path, rec.id).track
    fresh = new_record(track, score_walk(track), "live", "auto").meta
    assert load_record(tmp_path, rec.id).meta == {**fresh, "id": rec.id}
    assert (tmp_path / f"{rec.id}.npz").read_bytes() == skeleton
    assert sorted(files(tmp_path)) == [f"{rec.id}.json", f"{rec.id}.npz"]


@pytest.mark.parametrize("trust", ["trusted", "corrected"])
def test_hand_labels_survive(tmp_path, trust):
    rec = save_walk(tmp_path, trust, "p01")
    # Both disagree with what the rules say for this walk.
    make_old(tmp_path, rec.id, labels={
        "overall": "woata",
        "laws": {"straight_feet": "woata", **dict.fromkeys(OLD_NAMES, "goata")},
    })

    assert rescore(tmp_path) == Rescored(updated=1, current=0, relabel=1, failures=[])

    meta = load_record(tmp_path, rec.id).meta
    assert meta["labels"] == {"overall": "woata", "laws": {"straight_feet": "woata"}}
    assert (meta["trust"], meta["group"], meta["source"]) == (trust, "p01", "recorded")
    assert meta["rules_version"] == "4"
    assert "knee_vs_foot" in meta["laws"] and not set(OLD_NAMES) & set(meta["laws"])


def test_phone_walk_is_rescored(tmp_path):
    dataset = tmp_path / "phone"
    copytree(Path(__file__).parent / "fixtures" / "swift", dataset)
    [path] = dataset.glob("*.json")
    original = load_record(dataset, path.stem).meta
    make_old(dataset, path.stem)

    assert rescore(dataset) == Rescored(updated=1, current=0, relabel=0, failures=[])

    meta = load_record(dataset, path.stem).meta
    assert meta["labels"] == original["labels"]
    assert meta["overall"] == pytest.approx(original["overall"], abs=1e-6)
    assert (meta["id"], meta["source"], meta["rules_version"]) == (path.stem, "live", "4")


def test_older_walk_keeps_its_hand_labels_without_scores(tmp_path):
    old, shaped, damaged = (save_walk(tmp_path, "trusted", "p01") for _ in range(3))
    labels = {"overall": "goata", "laws": {"straight_feet": "goata"}}
    for rec, dropped in ((old, ("aspect", "roll")), (shaped, ()), (damaged, ("roll",))):
        make_old(tmp_path, rec.id, rules_version="3", labels=labels)
        skeleton = tmp_path / f"{rec.id}.npz"
        with np.load(skeleton) as arrays:
            saved = {name: arrays[name] for name in arrays.files if name not in dropped}
        np.savez_compressed(skeleton, **saved)

    result = rescore(tmp_path)

    assert (result.updated, result.relabel) == (2, 0)
    [failure] = result.failures
    assert failure.startswith(f"{damaged.id}: ")
    meta = load_record(tmp_path, old.id).meta
    assert meta["rules_version"] == "4"
    assert {law["reason"] for law in meta["laws"].values()} == {"picture shape not saved"}
    assert meta["overall"] is None
    assert meta["labels"] == labels
    assert load_record(tmp_path, shaped.id).meta["overall"] is not None


def test_current_walks_are_left_alone(tmp_path):
    current, old = save_walk(tmp_path), save_walk(tmp_path)
    make_old(tmp_path, old.id)
    before = (tmp_path / f"{current.id}.json").read_bytes()

    assert rescore(tmp_path) == Rescored(updated=1, current=1, relabel=0, failures=[])
    assert (tmp_path / f"{current.id}.json").read_bytes() == before

    after = files(tmp_path)
    assert rescore(tmp_path) == Rescored(updated=0, current=2, relabel=0, failures=[])
    assert files(tmp_path) == after


def test_newer_walk_stops_everything(tmp_path):
    old, newer = save_walk(tmp_path), save_walk(tmp_path)
    make_old(tmp_path, old.id)
    make_old(tmp_path, newer.id, rules_version="5")
    before = files(tmp_path)

    with pytest.raises(ValueError) as error:
        rescore(tmp_path)

    assert str(error.value) == "1 walk was scored with newer rules than this tool (4). Update the tool."
    assert files(tmp_path) == before


@pytest.mark.parametrize("damage", [
    "missing npz", "truncated npz", "empty npz", "truncated json", "no labels", "copied walk",
    "few landmarks",
])
def test_damaged_walk_is_named_and_the_rest_updated(tmp_path, damage):
    # The damaged walk sorts first, so the good one proves the run carried on.
    bad, good = sorted((save_walk(tmp_path, "trusted", "p01") for _ in range(2)), key=lambda r: r.id)
    make_old(tmp_path, good.id)
    make_old(tmp_path, bad.id)
    bad_id = bad.id
    skeleton, meta = tmp_path / f"{bad.id}.npz", tmp_path / f"{bad.id}.json"
    if damage == "missing npz":
        skeleton.unlink()
    elif damage == "truncated npz":
        skeleton.write_bytes(skeleton.read_bytes()[:100])
    elif damage == "empty npz":
        skeleton.write_bytes(b"")
    elif damage == "truncated json":
        meta.write_bytes(meta.read_bytes()[:100])
    elif damage == "no labels":
        data = json.loads(meta.read_text(encoding="utf-8"))
        del data["labels"]
        meta.write_text(json.dumps(data), encoding="utf-8")
    elif damage == "few landmarks":
        with np.load(skeleton) as arrays:
            saved = dict(arrays)
        np.savez_compressed(skeleton, **{**saved, "world": saved["world"][:, :5]})
    else:
        # A hand-made backup must never be written over the walk it was copied from.
        bad_id = f"{bad.id} - Copy"
        (tmp_path / f"{bad_id}.json").write_bytes(meta.read_bytes())
        (tmp_path / f"{bad_id}.npz").write_bytes(skeleton.read_bytes())
    untouched = {name: data for name, data in files(tmp_path).items() if name.startswith(bad_id)}

    result = rescore(tmp_path)

    assert result.updated == (2 if damage == "copied walk" else 1)
    [failure] = result.failures
    assert failure.startswith(f"{bad_id}: ")
    if damage == "copied walk":
        assert failure.endswith("rename or delete the file")
    assert {name: files(tmp_path)[name] for name in untouched} == untouched
    assert load_record(tmp_path, good.id).meta["rules_version"] == "4"


def test_failed_write_is_named_and_not_counted(tmp_path, monkeypatch):
    bad, good = sorted((save_walk(tmp_path, "trusted", "p01") for _ in range(2)), key=lambda r: r.id)
    make_old(tmp_path, bad.id)
    make_old(tmp_path, good.id)
    before = files(tmp_path)
    replace = Path.replace

    def locked(source, target):
        if Path(target).name == f"{bad.id}.json":
            raise PermissionError("file is locked")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", locked)

    result = rescore(tmp_path)

    assert result == Rescored(
        updated=1, current=0, relabel=1, failures=[f"{bad.id}: PermissionError: file is locked"],
    )
    after = files(tmp_path)
    assert after.keys() == before.keys()
    assert after[f"{bad.id}.json"] == before[f"{bad.id}.json"]
    assert load_record(tmp_path, good.id).meta["rules_version"] == "4"


@pytest.mark.parametrize(("versions", "expected"), [
    ([], None),
    (["4", "4"], None),
    (["2"], "1 walk was scored with older rules. Run: uv run goata rescore"),
    (["2", "", None, "4"], "3 walks were scored with older rules. Run: uv run goata rescore"),
    (["5", "2"], "1 walk was scored with newer rules than this tool (4). Update the tool."),
    (["5", "10"], "2 walks were scored with newer rules than this tool (4). Update the tool."),
])
def test_problem_text(versions, expected):
    metas = [{} if version is None else {"rules_version": version} for version in versions]
    assert rules_problem(metas, Path("dataset")) == expected


def test_problem_text_names_a_custom_dataset():
    assert rules_problem([{"rules_version": "2"}], Path("my walks")) == (
        '1 walk was scored with older rules. Run: uv run goata rescore "my walks"'
    )
