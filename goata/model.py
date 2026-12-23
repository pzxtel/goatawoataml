"""Train on human labels and compare against the rules on held-out people."""

import json
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

from goata.laws import LAWS, RULES_VERSION, overall_label
from goata.views import VIEWS

FEATURE_NAMES: list[str] = [law.name for law in LAWS] + [f"seen_{view}" for view in VIEWS]


@dataclass
class TrainResult:
    model: object | None
    n_train: int
    evaluation: dict | None
    top_features: list[tuple[str, float]]
    message: str | None


def features(meta: dict) -> np.ndarray:
    measurements = [meta["laws"][law.name]["measurement"] for law in LAWS]
    seen = [view in meta["views_seen"] for view in VIEWS]
    return np.asarray(measurements + seen, dtype=float)


def _fit(rows: np.ndarray, labels: np.ndarray) -> HistGradientBoostingClassifier:
    # The default leaf size of 20 prevents any split in a 30-walk fold.
    leaf_size = min(5, max(1, len(labels) // 5))
    return HistGradientBoostingClassifier(
        min_samples_leaf=leaf_size, random_state=0,
    ).fit(rows, labels)


def _evaluate(
    records: list[dict], rows: np.ndarray, labels: np.ndarray,
) -> tuple[dict | None, str | None]:
    trusted = np.flatnonzero([meta["trust"] == "trusted" for meta in records])
    groups = np.asarray([(meta.get("group") or "").strip() for meta in records])
    if "" in groups[trusted]:
        return None, "need a group for every labelled trusted walk to evaluate"
    if len(set(groups[trusted])) < 2:
        return None, "need trusted walks from at least 2 people to evaluate"
    if any(records[index].get("rules_version") != RULES_VERSION for index in trusted):
        return None, f"need trusted scores from the current rules version ({RULES_VERSION}) to compare"

    model_correct = 0
    for _, test_indices in LeaveOneGroupOut().split(rows[trusted], groups=groups[trusted]):
        held_out = trusted[test_indices]
        # A corrected walk can belong to the same consenting person, and one without a group may.
        fit = (groups != groups[held_out[0]]) & (groups != "")
        if len(set(labels[fit])) < 2:
            return None, "a held-out fold has fewer than two training classes"
        predictions = _fit(rows[fit], labels[fit]).predict(rows[held_out])
        model_correct += int(np.count_nonzero(predictions == labels[held_out]))

    rule_predictions = [overall_label(records[index]["overall"]) for index in trusted]
    n_heldout = len(trusted)
    rules_correct = sum(
        prediction is not None and prediction == label
        for prediction, label in zip(rule_predictions, labels[trusted], strict=True)
    )
    evaluation = {
        "n_heldout": n_heldout,
        "model_acc": model_correct / n_heldout,
        "rules_acc": rules_correct / n_heldout,
        "rules_coverage": sum(prediction is not None for prediction in rule_predictions) / n_heldout,
    }
    message = "The model did not beat the rules." if model_correct <= rules_correct else None
    return evaluation, message


def train(metas: list[dict]) -> TrainResult:
    records = [
        meta for meta in metas
        if meta["trust"] in {"trusted", "corrected"}
        and meta.get("labels", {}).get("overall") is not None
    ]
    labels = np.asarray([meta["labels"]["overall"] for meta in records])
    n_train = len(records)
    if len(set(labels)) < 2:
        return TrainResult(None, n_train, None, [], "need at least two different overall labels to train")

    rows = np.stack([features(meta) for meta in records])
    # Tiny fits and repeated predictions are quicker without native thread fan-out.
    with threadpool_limits(limits=1):
        evaluation, message = _evaluate(records, rows, labels)
        model = _fit(rows, labels)
        importance = permutation_importance(model, rows, labels, random_state=0)
    top_features = sorted(
        zip(FEATURE_NAMES, map(float, importance.importances_mean), strict=True),
        key=lambda feature: feature[1],
        reverse=True,
    )[:5]
    return TrainResult(model, n_train, evaluation, top_features, message)


def save_result(r: TrainResult, models_dir: Path) -> None:
    model_path = models_dir / "model.joblib"
    report_path = models_dir / "model_report.json"
    if r.model is None and model_path.exists():
        return

    report = json.dumps({
        "n_train": r.n_train,
        "evaluation": r.evaluation,
        "rules_version": RULES_VERSION if r.evaluation is not None else None,
        "top_features": r.top_features,
        "top_features_basis": "training-set permutation importance",
        "message": r.message,
    }, indent=2, allow_nan=False)
    models_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=models_dir) as staging_dir:
        staging = Path(staging_dir)
        staged_report = staging / report_path.name
        staged_report.write_text(report + "\n", encoding="utf-8")
        if r.model is None:
            staged_report.replace(report_path)
            return

        staged_model = staging / model_path.name
        joblib.dump(r.model, staged_model)
        previous_report = staging / "previous_report.json"
        if report_path.exists():
            copyfile(report_path, previous_report)
        staged_report.replace(report_path)
        try:
            staged_model.replace(model_path)
        except OSError:
            if previous_report.exists():
                previous_report.replace(report_path)
            else:
                report_path.unlink()
            raise
