import json

from goata.cli import main
from goata.report import build_report


def _meta(trust="trusted", score=80, label="goata"):
    return {
        "source": "recorded",
        "trust": trust,
        "rules_version": "1",
        "laws": {"straight_feet": {
            "score": score, "measurement": 5 if score is not None and score >= 50 else 25,
        }},
        "labels": {"laws": {"straight_feet": label}, "overall": None},
    }


def test_counts_and_agreement(tmp_path):
    trusted = _meta()
    disagreement = _meta(score=20)
    auto = _meta(trust="auto")
    auto["source"] = "live"
    auto["labels"]["overall"] = "goata"
    corrected = _meta(trust="corrected", score=20)
    corrected["labels"]["overall"] = "borderline"

    report = build_report([trusted, disagreement, auto, corrected], tmp_path)

    assert "recorded / trusted: 2" in report
    assert "live / auto: 1" in report
    assert "recorded / corrected: 1" in report
    assert "2/4 walks have an overall label (including automatic labels)" in report
    assert "Straight feet: 1/2 (50%)" in report


def test_mixed_rules_versions_keep_agreement_and_quartiles_separate(tmp_path):
    first = _meta(score=50)
    second = _meta(score=20)
    third = _meta(score=20, label="woata")
    for meta in (second, third):
        meta["rules_version"] = "2"
    third["laws"]["straight_feet"]["measurement"] = 35

    report = build_report([third, first, second], tmp_path)

    assert "Mixed rules versions: 1, 2" in report.splitlines()
    assert "Agreement with trusted labels (rules version 1)\n  Straight feet: 1/1 (100%)" in report
    assert "Agreement with trusted labels (rules version 2)\n  Straight feet: 1/2 (50%)" in report
    assert (
        "Trusted measurements (rules version 1)\n"
        "  Straight feet (deg): GOATA 5 [5-5], WOATA no measurements"
    ) in report
    assert (
        "Trusted measurements (rules version 2)\n"
        "  Straight feet (deg): GOATA 25 [25-25], WOATA 35 [35-35]"
    ) in report


def test_agreement_and_quartiles_use_independent_available_data(tmp_path):
    missing_score = _meta(score=None, label="woata")
    missing_measurement = _meta(score=20)
    missing_measurement["laws"]["straight_feet"].pop("measurement")
    missing_label = _meta()
    missing_label.pop("labels")
    cant_tell = _meta(label="cant_tell")
    low = _meta(score=80, label="woata")
    low["laws"]["straight_feet"]["measurement"] = 0

    report = build_report(
        [missing_score, missing_measurement, missing_label, cant_tell, low], tmp_path,
    )

    assert "Straight feet: 0/2 (0%)" in report
    assert "Narrow base: no comparable labels" in report
    assert "Straight feet (deg): GOATA no measurements, WOATA 12.5 [6.25-18.75]" in report


def test_report_empty_dataset(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert main(["report"]) == 0
    report = capsys.readouterr().out
    assert "0/0 walks have an overall label" in report
    assert "No saved model report" in report


def test_report_reads_saved_historical_model_report(tmp_path, capsys):
    dataset = tmp_path / "walks"
    dataset.mkdir()
    (dataset / "walk.json").write_text(json.dumps(_meta()), encoding="utf-8")
    models = tmp_path / "saved"
    models.mkdir()
    (models / "model_report.json").write_text(json.dumps({
        "rules_version": "0",
        "n_train": 10,
        "evaluation": {"n_heldout": 4, "model_acc": 0.5, "rules_acc": 0.75, "rules_coverage": 1},
        "top_features": [["straight_feet", 0.25]],
        "top_features_basis": "training-set permutation importance",
        "message": "The model did not beat the rules.",
    }), encoding="utf-8")

    assert main(["report", str(dataset), "--models", str(models)]) == 0

    report = capsys.readouterr().out
    assert "0/1 walks have an overall label" in report
    historical = report.split("Last saved model report (historical, rules version 0)\n")[1]
    assert "Eligible training walks: 10" in historical
    assert "On 4 held-out trusted walks" in historical
    assert "model accuracy 50.0%, rules accuracy 75.0%, rules coverage 100.0%" in historical
    assert "The model did not beat the rules." in historical
    assert "Top features by training-set permutation importance" in historical
    assert "straight_feet: 0.250" in historical


def test_report_leads_with_the_rescore_advice_and_still_reports(tmp_path, capsys):
    (tmp_path / "walk.json").write_text(json.dumps(_meta()), encoding="utf-8")

    assert main(["report", str(tmp_path), "--models", str(tmp_path / "models")]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f'1 walk was scored with older rules. Run: uv run goata rescore "{tmp_path}"'
    assert lines[1] == "Walks by source and trust"
    assert lines[-1] == "No saved model report"
