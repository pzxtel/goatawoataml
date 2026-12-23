import json

import joblib
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from goata.cli import main
from goata.laws import LAWS, RULES_VERSION
from goata.model import FEATURE_NAMES, features, save_result, train


def _meta(straight_feet=8.0, label="goata", group="p01", trust="trusted"):
    return {
        "id": "synthetic",
        "fps": 30.0,
        "duration_s": 3.0,
        "n_contacts": 6,
        "source": "recorded",
        "trust": trust,
        "group": group,
        "rules_version": RULES_VERSION,
        "views_seen": ["front"],
        "laws": {
            law.name: {
                "measurement": straight_feet if law.name == "straight_feet" else None,
                "score": None,
                "reason": None,
            }
            for law in LAWS
        },
        "overall": {"goata": 80, "borderline": 50, "woata": 20}.get(label),
        "overall_laws": [],
        "labels": {"overall": label, "laws": {}},
    }


def _dataset(groups, per_group, only=None):
    rng = np.random.default_rng(0)
    metas = []
    for group in range(1, groups + 1):
        for index in range(per_group):
            label = only or ("goata" if index < per_group // 2 else "woata")
            bounds = (0, 10) if label == "goata" else (15, 30)
            metas.append(_meta(float(rng.uniform(*bounds)), label, f"p{group:02d}"))
    return metas


def test_features_nan_for_null():
    row = features(_meta(straight_feet=None))
    assert np.isnan(row[0])
    assert dict(zip(FEATURE_NAMES[-4:], row[-4:], strict=True)) == {
        "seen_front": 1.0, "seen_back": 0.0, "seen_side": 0.0, "seen_diagonal": 0.0,
    }


def test_train_and_evaluate():
    result = train(_dataset(groups=3, per_group=15))
    assert result.model is not None and result.evaluation["n_heldout"] == 45
    assert 0 <= result.evaluation["rules_acc"] <= 1
    assert result.evaluation["model_acc"] >= 0.8
    assert result.top_features[0][0] == "straight_feet"


def test_one_person_cannot_evaluate():
    result = train(_dataset(groups=1, per_group=15))
    assert result.model is not None
    assert result.evaluation is None and "2 people" in result.message


def test_one_class_cannot_train():
    result = train(_dataset(groups=3, per_group=5, only="goata"))
    assert result.model is None and "two different" in result.message


def test_only_reviewed_walks_with_overall_labels_train():
    metas = _dataset(groups=3, per_group=15)
    metas.extend([
        _meta(trust="auto"),
        _meta(label=None, group=""),
        _meta(trust="corrected", group=""),
    ])
    result = train(metas)
    assert result.n_train == 46
    assert result.evaluation["n_heldout"] == 45


def test_corrected_walk_from_held_out_person_cannot_rescue_single_class_fold():
    metas = [
        _meta(group="p01"),
        _meta(22, "woata", "p02"),
        _meta(group="p01", trust="corrected"),
        _meta(22, "woata", "p03", trust="corrected"),
    ]
    result = train(metas)
    assert result.model is not None
    assert result.evaluation is None
    assert "fewer than two" in result.message


def test_corrected_walks_from_other_people_can_rescue_folds():
    metas = [
        _meta(group="p01"),
        _meta(22, "woata", "p02"),
        _meta(group="p03", trust="corrected"),
        _meta(22, "woata", "p03", trust="corrected"),
    ]
    assert train(metas).evaluation["n_heldout"] == 2


@pytest.mark.parametrize("group", ["", None, "  "])
def test_walks_without_a_group_cannot_rescue_single_class_folds(group):
    # They could be the held-out person's own.
    metas = [
        _meta(group="p01"),
        _meta(22, "woata", "p02"),
        _meta(group=group, trust="corrected"),
        _meta(22, "woata", group, trust="corrected"),
    ]
    result = train(metas)
    assert result.model is not None and result.n_train == 4
    assert result.evaluation is None
    assert "fewer than two" in result.message


@pytest.mark.parametrize("group", ["", None, "  "])
def test_missing_trusted_group_prevents_comparison(group):
    metas = _dataset(groups=3, per_group=15)
    metas[0]["group"] = group
    result = train(metas)
    assert result.model is not None
    assert result.evaluation is None
    assert "group" in result.message


def test_rules_abstention_counts_as_wrong():
    metas = _dataset(groups=3, per_group=15)
    metas[0]["overall"] = None
    result = train(metas)
    assert result.evaluation["rules_acc"] == pytest.approx(44 / 45)
    assert result.evaluation["rules_coverage"] == pytest.approx(44 / 45)


def test_old_trusted_scores_prevent_current_rules_comparison():
    metas = _dataset(groups=3, per_group=15)
    metas[0]["rules_version"] = "old"
    result = train(metas)
    assert result.model is not None
    assert result.evaluation is None
    assert "rules version" in result.message


def test_train_cli_saves_artifacts_and_explains_tie(tmp_path, capsys):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    models = tmp_path / "models"
    metas = _dataset(groups=3, per_group=15)
    for index, meta in enumerate(metas):
        (dataset / f"{index:02}.json").write_text(json.dumps(meta), encoding="utf-8")

    assert main(["train", str(dataset), "--models", str(models)]) == 0
    output = capsys.readouterr().out
    assert "45" in output
    assert "did not beat the rules" in output
    assert "coverage" in output
    assert "training-set" in output
    report = json.loads((models / "model_report.json").read_text(encoding="utf-8"))
    assert report["n_train"] == 45
    assert report["rules_version"] == RULES_VERSION
    assert set(report["evaluation"]) == {"n_heldout", "model_acc", "rules_acc", "rules_coverage"}
    assert report["evaluation"]["model_acc"] == report["evaluation"]["rules_acc"]
    assert report["top_features"][0][0] == "straight_feet"
    assert "training-set" in report["top_features_basis"]
    assert "did not beat the rules" in report["message"]
    model = joblib.load(models / "model.joblib")
    with threadpool_limits(limits=1):
        assert model.predict([features(metas[0])]).tolist() == ["goata"]


def test_no_fit_preserves_previous_model_and_report(tmp_path):
    save_result(train(_dataset(groups=3, per_group=15)), tmp_path)
    model = tmp_path / "model.joblib"
    report = tmp_path / "model_report.json"
    before = model.read_bytes(), report.read_bytes()
    save_result(train([]), tmp_path)
    assert (model.read_bytes(), report.read_bytes()) == before


def test_no_fit_without_previous_model_saves_failure_report(tmp_path):
    models = tmp_path / "models"
    result = train([])
    save_result(result, models)
    assert not (models / "model.joblib").exists()
    report = json.loads((models / "model_report.json").read_text(encoding="utf-8"))
    assert report["evaluation"] is None
    assert "two different" in report["message"]


def test_save_failure_keeps_previous_artifacts(tmp_path, monkeypatch):
    model = tmp_path / "model.joblib"
    report = tmp_path / "model_report.json"
    save_result(train(_dataset(groups=3, per_group=15)), tmp_path)
    before = model.read_bytes(), report.read_bytes()
    path_type = type(model)
    replace = path_type.replace

    def fail_model_replace(source, target):
        if target == model:
            raise PermissionError("model file is locked")
        return replace(source, target)

    monkeypatch.setattr(path_type, "replace", fail_model_replace)
    with pytest.raises(PermissionError, match="model file is locked"):
        save_result(train(_dataset(groups=2, per_group=15)), tmp_path)
    assert (model.read_bytes(), report.read_bytes()) == before
