"""Read-only dataset, calibration and saved model reporting."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from goata.laws import LAWS, law_label


def _quartiles(values: list[float]) -> str:
    if not values:
        return "no measurements"
    lower, median, upper = np.percentile(values, [25, 50, 75])
    return f"{median:.6g} [{lower:.6g}-{upper:.6g}]"


def _calibration(trusted: list[dict]) -> tuple[list[str], list[str]]:
    agreement = []
    measurements = []
    for law in LAWS:
        agree = comparable = 0
        by_label: dict[str, list[float]] = {"goata": [], "woata": []}
        for meta in trusted:
            labels = (meta.get("labels") or {}).get("laws") or {}
            label = labels.get(law.name)
            if label not in by_label:
                continue
            result = (meta.get("laws") or {}).get(law.name) or {}
            rule = law_label(result.get("score"))
            if rule != "cant_tell":
                comparable += 1
                agree += rule == label
            value = result.get("measurement")
            if value is not None:
                by_label[label].append(value)

        comparison = (
            f"{agree}/{comparable} ({agree / comparable:.0%})"
            if comparable else "no comparable labels"
        )
        agreement.append(f"  {law.label}: {comparison}")
        measurements.append(
            f"  {law.label} ({law.unit}): "
            f"GOATA {_quartiles(by_label['goata'])}, WOATA {_quartiles(by_label['woata'])}"
        )
    return agreement, measurements


def _saved_model_report(models_dir: Path) -> list[str]:
    try:
        report = json.loads((models_dir / "model_report.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ["No saved model report"]

    version = report.get("rules_version")
    context = "historical" if version is None else f"historical, rules version {version}"
    lines = [f"Last saved model report ({context})", f"Eligible training walks: {report['n_train']}"]
    evaluation = report.get("evaluation")
    if evaluation is not None:
        lines.append(
            f"On {evaluation['n_heldout']} held-out trusted walks, "
            f"model accuracy {evaluation['model_acc']:.1%}, "
            f"rules accuracy {evaluation['rules_acc']:.1%}, "
            f"rules coverage {evaluation['rules_coverage']:.1%}."
        )
    if message := report.get("message"):
        lines.append(message)
    if features := report.get("top_features"):
        basis = report.get("top_features_basis")
        lines.append(f"Top features by {basis}" if basis else "Top features")
        lines.extend(f"  {name}: {importance:.3f}" for name, importance in features)
    return lines


def build_report(metas: list[dict], models_dir: Path) -> str:
    counts = Counter((meta["source"], meta["trust"]) for meta in metas)
    lines = ["Walks by source and trust"]
    lines.extend(f"  {source} / {trust}: {count}" for (source, trust), count in sorted(counts.items()))
    if not counts:
        lines.append("  No walks")
    labeled = sum((meta.get("labels") or {}).get("overall") is not None for meta in metas)
    lines.append(f"{labeled}/{len(metas)} walks have an overall label (including automatic labels)")

    by_version: dict[str, list[dict]] = {}
    for meta in metas:
        version = meta.get("rules_version") or ""
        trusted = by_version.setdefault(version, [])
        if meta["trust"] == "trusted":
            trusted.append(meta)
    versions = sorted(version for version in by_version if version)
    if len(versions) > 1:
        lines.append(f"Mixed rules versions: {', '.join(versions)}. Re-analyze old videos before comparing")

    agreements = []
    measurements = []
    for version, trusted in sorted(by_version.items()):
        version_label = version or "unknown"
        agreement, quartiles = _calibration(trusted)
        agreements.extend(["", f"Agreement with trusted labels (rules version {version_label})", *agreement])
        measurements.extend(["", f"Trusted measurements (rules version {version_label})", *quartiles])
    if not by_version:
        agreements = ["", "Agreement with trusted labels: no comparable labels"]
        measurements = ["", "Trusted measurements: no measurements"]

    return "\n".join([*lines, *agreements, *measurements, "", *_saved_model_report(models_dir)])
