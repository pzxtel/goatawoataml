import os
from pathlib import Path

import numpy as np
import pytest

from goata.analyze import analyze_video, format_readout
from goata.cli import main
from goata.laws import score_walk
from goata.record import load_record, new_record, video_for
from goata.track import LEFT_ANKLE
from tests.synth import synth_walk
from tests.test_rescore import make_old, save_walk


@pytest.fixture
def mock_pose(monkeypatch):
    def use_track(track):
        monkeypatch.setattr("goata.analyze.extract_raw", lambda video, model: track)
        monkeypatch.setattr("goata.analyze.ensure_model", lambda directory: directory / "m.task")

    return use_track


def test_readout_lines():
    track = synth_walk()
    rec = new_record(track, score_walk(track), "recorded", "auto")
    rec.id = "3f2a1b9c000000000000000000000000"
    rec.meta["n_contacts"] = 9
    rec.meta["views_seen"] = ["front", "diagonal"]
    rec.meta["laws"]["straight_feet"]["score"] = 34.0
    rec.meta["laws"]["ankle_collapse"]["score"] = -0.0
    rec.meta["overall"] = 68.0
    rec.meta["overall_laws"] = ["straight_feet", "narrow_base", "knee_bow", "level_columns", "head_control"]

    lines = format_readout(rec).splitlines()
    assert len(lines) == 12
    assert lines[0] == "Walk 3f2a1b9c · 9 steps · views: front, diagonal"
    assert lines[1] == "  Straight feet          34"
    assert lines[6] == "  Back chain / stack      —   can't tell (no side/diagonal view)"
    assert lines[-2] == "  Ankle collapse (exp)    0"
    assert lines[-1] == "  Overall                68   (from 5 laws)"


def test_missing_overall_with_two_visible_laws():
    track = synth_walk()
    rec = new_record(track, score_walk(track), "recorded", "auto")
    rec.meta["overall"] = None
    rec.meta["overall_laws"] = ["straight_feet", "head_control"]
    assert format_readout(rec).splitlines()[-1] == "  Overall                 —   can't tell"


@pytest.mark.parametrize("brief", [False, True], ids=["no-person", "brief-pose"])
def test_no_walk_found(mock_pose, tmp_path, capsys, brief):
    track = synth_walk()
    track.world[20 if brief else 0:] = np.nan
    mock_pose(track)
    dataset = tmp_path / "ds"
    video = tmp_path / "clip.mp4"
    video.touch()

    assert main(["analyze", str(video), "--dataset", str(dataset)]) == 0
    assert capsys.readouterr().out == "No walk found in clip.mp4\n"
    assert not list(dataset.glob("*"))


def test_trusted_analyze_writes_each_clean_stretch_and_private_link(mock_pose, tmp_path):
    track = synth_walk(n_steps=18)
    track.world[120:150] = np.nan
    mock_pose(track)
    video = tmp_path / "clip.mov"
    video.touch()
    dataset = tmp_path / "ds"
    private = tmp_path / "priv"
    records = analyze_video(video, dataset, private, tmp_path, trusted=True, group="p01")

    assert [(rec.track.t[0], rec.track.t[-1]) for rec in records] == [
        (track.t[0], track.t[119]), (track.t[150], track.t[-1]),
    ]
    assert len(list(dataset.iterdir())) == 4
    for rec in records:
        saved = load_record(dataset, rec.id)
        assert saved.meta["trust"] == "trusted"
        assert saved.meta["group"] == "p01"
        assert saved.meta["labels"] == {"laws": {}, "overall": None}
        assert "clip.mov" not in (dataset / f"{rec.id}.json").read_text()
        assert video_for(private, rec.id) == video.resolve()
        assert np.isfinite(saved.track.world[:, [23, 24]]).all()


def test_cli_analyzes_multiple_videos_without_auto_links(mock_pose, tmp_path, capsys, monkeypatch):
    track = synth_walk(n_steps=18, turn_to_yaw=90)
    track.world[:15] = np.nan
    track.world[120:150] = np.nan
    track.visibility[15:120, LEFT_ANKLE] = 0
    mock_pose(track)
    previews = []
    monkeypatch.setattr("goata.cli.show_preview", lambda *args: previews.append(args))
    dataset = tmp_path / "ds"
    private = tmp_path / "priv"
    for name in ("first.mov", "second.mov"):
        (tmp_path / name).touch()

    assert main([
        "analyze", str(tmp_path / "first.mov"), str(tmp_path / "second.mov"),
        "--source", "live", "--show", "--dataset", str(dataset),
        "--private", str(private), "--models", str(tmp_path / "models"),
    ]) == 0
    output = capsys.readouterr().out
    records = [load_record(dataset, path.stem) for path in dataset.glob("*.json")]
    assert len(records) == 4
    for rec in records:
        assert f"Walk {rec.id[:8]} · " in output
        assert rec.meta["trust"] == "auto"
        assert rec.meta["source"] == "live"
        assert rec.meta["labels"]["laws"]
    assert not private.exists()
    assert [video for video, _ in previews] == [tmp_path / "first.mov", tmp_path / "second.mov"]
    for _, first in previews:
        np.testing.assert_array_equal(first.t, track.t[15:120])
        assert np.isnan(first.image[:, LEFT_ANKLE]).all()


@pytest.mark.parametrize(("source", "trusted", "group", "error"), [
    ("other", False, "", "source"),
    ("recorded", True, "", "--trusted needs --group"),
    ("recorded", True, "  ", "--trusted needs --group"),
    ("recorded", True, "clip.mov", "group"),
    ("recorded", True, "dir/clip", "group"),
    ("recorded", False, "dir\\clip", "group"),
    ("recorded", False, "C:clip", "group"),
])
def test_analyze_rejects_invalid_metadata(tmp_path, source, trusted, group, error):
    with pytest.raises(ValueError, match=error):
        analyze_video(
            tmp_path / "clip.mov", tmp_path / "ds", tmp_path / "priv", tmp_path / "models",
            source=source, trusted=trusted, group=group,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("command", ["analyze", "train"])
@pytest.mark.parametrize("relative", ["ds", "ds/child", "other/../ds/child"])
def test_models_stay_outside_publishable_dataset(tmp_path, monkeypatch, capsys, command, relative):
    def unexpected_download(directory):
        pytest.fail("Model download started before checking paths")

    monkeypatch.setattr("goata.analyze.ensure_model", unexpected_download)
    dataset = tmp_path / "ds"
    args = ["analyze", "clip.mov", "--dataset"] if command == "analyze" else ["train"]
    assert main([*args, str(dataset), "--models", str(tmp_path / relative)]) == 1
    assert "--models must be outside" in capsys.readouterr().err
    assert not dataset.exists()


@pytest.mark.parametrize("relative", ["ds", "ds/child", "other/../ds/child"])
def test_trusted_rejects_private_directory_in_dataset(tmp_path, relative):
    dataset = tmp_path / "ds"
    private = tmp_path / relative
    with pytest.raises(ValueError, match="private.*outside.*dataset"):
        analyze_video(
            tmp_path / "clip.mov", dataset, private, tmp_path / "models",
            trusted=True, group="p01",
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows aliases trailing dots in paths")
@pytest.mark.parametrize(("dataset", "private"), [
    ("ds", "ds."),
    ("ds", "ds./child"),
    ("ds.", "ds/child"),
])
def test_trusted_rejects_windows_alias_of_uncreated_dataset(
    mock_pose, tmp_path, dataset, private,
):
    mock_pose(synth_walk())
    with pytest.raises(ValueError, match="private.*outside.*dataset"):
        analyze_video(
            tmp_path / "clip.mov", tmp_path / dataset, tmp_path / private, tmp_path / "models",
            trusted=True, group="p01",
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows extended drive paths")
def test_trusted_rejects_extended_path_to_dataset(mock_pose, tmp_path):
    mock_pose(synth_walk())
    dataset = tmp_path / "ds"
    private = Path("\\\\?\\" + str(dataset)) / "child"
    with pytest.raises(ValueError, match="private.*outside.*dataset"):
        analyze_video(
            tmp_path / "clip.mov", dataset, private, tmp_path / "models",
            trusted=True, group="p01",
        )
    assert not list(tmp_path.iterdir())


def test_cli_reports_decode_error_without_traceback(monkeypatch, tmp_path, capsys):
    def cannot_decode(video, model):
        raise ValueError(f"Can't read {video.name}: re-export it as H.264")

    monkeypatch.setattr("goata.analyze.ensure_model", lambda directory: directory / "m.task")
    monkeypatch.setattr("goata.analyze.extract_raw", cannot_decode)

    video = tmp_path / "clip.mov"
    video.touch()
    assert main(["analyze", str(video)]) != 0
    assert capsys.readouterr().err == "Can't read clip.mov: re-export it as H.264\n"


def test_cli_reports_cached_model_failure_without_traceback(tmp_path, capsys):
    (tmp_path / "pose_landmarker_full.task").touch()
    video = tmp_path / "clip.mov"
    video.touch()
    assert main(["analyze", str(video), "--models", str(tmp_path)]) != 0
    assert "pose_landmarker_full.task" in capsys.readouterr().err


def test_trusted_link_failure_leaves_no_orphan_record(mock_pose, tmp_path, capsys):
    mock_pose(synth_walk())
    dataset = tmp_path / "ds"
    private = tmp_path / "priv"
    private.write_text("not a directory")
    video = tmp_path / "clip.mov"
    video.touch()

    assert main([
        "analyze", str(video), "--trusted", "--group", "walk-01_a",
        "--dataset", str(dataset), "--private", str(private),
    ]) != 0
    assert "priv" in capsys.readouterr().err
    assert not list(dataset.glob("*"))


def test_cli_processes_other_videos_after_decode_failure(mock_pose, monkeypatch, tmp_path, capsys):
    videos = [tmp_path / name for name in ("first.mov", "broken.mov", "last.mov")]
    for video in videos:
        video.touch()
    dataset, private = tmp_path / "ds", tmp_path / "private"
    track = synth_walk()
    mock_pose(track)

    def extract(video, model):
        if video == videos[1]:
            raise ValueError(f"Can't read {video.name}")
        return track

    monkeypatch.setattr("goata.analyze.extract_raw", extract)
    assert main([
        "analyze", *map(str, videos), "--trusted", "--group", "p01",
        "--dataset", str(dataset), "--private", str(private),
    ]) == 1
    result = capsys.readouterr()
    assert result.out.count("Walk ") == 2
    assert result.err == "Can't read broken.mov\n"
    assert {video_for(private, path.stem) for path in dataset.glob("*.json")} == {
        videos[0].resolve(), videos[2].resolve(),
    }


@pytest.mark.parametrize("location", ["missing", "directory", "inside dataset"])
def test_cli_rejects_invalid_video_path_without_model_work(monkeypatch, tmp_path, capsys, location):
    def unexpected_download(directory):
        pytest.fail("Model work started for an invalid video input")

    monkeypatch.setattr("goata.analyze.ensure_model", unexpected_download)
    dataset = tmp_path / "ds"
    video = tmp_path / "walk.mov"
    if location == "directory":
        video.mkdir()
    elif location == "inside dataset":
        dataset.mkdir()
        video = dataset / video.name
        video.touch()

    assert main(["analyze", str(video), "--dataset", str(dataset)]) == 1
    error = capsys.readouterr().err
    expected = "outside the dataset directory" if location == "inside dataset" else "Video file not found"
    assert expected in error and "H.264" not in error
    assert not list(dataset.glob("*.json"))


def test_analyze_group_help_describes_public_codes(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["analyze", "--help"])
    assert exc.value.code == 0
    assert "public made-up code" in " ".join(capsys.readouterr().out.lower().split())


def test_cli_rescore_reports_counts_and_lost_labels(tmp_path, capsys):
    current, auto, human = save_walk(tmp_path), save_walk(tmp_path), save_walk(tmp_path, "trusted", "p01")
    make_old(tmp_path, auto.id)
    make_old(tmp_path, human.id)

    assert main(["rescore", str(tmp_path)]) == 0
    result = capsys.readouterr()
    assert result.out == (
        "Rescored 2 walks. 1 was already current.\n"
        "1 hand-labelled walk lost labels for renamed laws. "
        f'Add them again with: uv run goata label "{tmp_path}"\n'
    )
    assert result.err == ""


def test_cli_rescore_defaults_to_dataset_and_fails_on_a_damaged_walk(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    good, bad = save_walk(Path("dataset")), save_walk(Path("dataset"))
    make_old(Path("dataset"), good.id)
    make_old(Path("dataset"), bad.id)
    (Path("dataset") / f"{bad.id}.npz").unlink()

    assert main(["rescore"]) == 1
    result = capsys.readouterr()
    assert result.out == "Rescored 1 walk. 0 were already current.\n"
    assert result.err.startswith(f"{bad.id}: ")


def test_cli_rescore_relabel_advice_for_the_default_dataset(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_old(Path("dataset"), save_walk(Path("dataset"), "trusted", "p01").id)

    assert main(["rescore"]) == 0
    assert capsys.readouterr().out.endswith("Add them again with: uv run goata label\n")


def test_cli_rescore_names_a_missing_folder(tmp_path, capsys):
    missing = tmp_path / "no such walks"

    assert main(["rescore", str(missing)]) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert result.err == f"No dataset folder at {missing}\n"
    assert not missing.exists()


def test_cli_rescore_accepts_an_empty_folder(tmp_path, capsys):
    assert main(["rescore", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "Rescored 0 walks. 0 were already current.\n"


def test_cli_rescore_stops_on_newer_walks(tmp_path, capsys):
    make_old(tmp_path, save_walk(tmp_path).id, rules_version="4")

    assert main(["rescore", str(tmp_path)]) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert result.err == "1 walk was scored with newer rules than this tool (3). Update the tool.\n"


def test_cli_train_stops_on_old_walks_before_training_or_writing(tmp_path, capsys, monkeypatch):
    dataset, models = tmp_path / "walks", tmp_path / "models"
    make_old(dataset, save_walk(dataset, "trusted", "p01").id)
    monkeypatch.setattr("goata.model.train", lambda metas: pytest.fail("Trained on old walks"))

    assert main(["train", str(dataset), "--models", str(models)]) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert result.err == (
        f'1 walk was scored with older rules. Run: uv run goata rescore "{dataset}"\n'
    )
    assert not models.exists()
