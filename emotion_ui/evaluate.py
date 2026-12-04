"""Calibrate and evaluate the emotion model before release (UC-N12/N14, QA4).

Usage (from the repository root, in the project venv):

    python -m emotion_ui.evaluate --data data/fer/validation
    python -m emotion_ui.evaluate --data data/fer/validation --write   # also updates model_card.json

--data is the Kaggle "face-expression-recognition-dataset" validation folder (one sub-folder per
label). The training notebook only used it to watch training, so it can be split 50/50 (stratified,
seed 42): the first half fits the temperature, picks the "Not sure" threshold and chooses the resize
mode; the second half is only used to report results.
"""
import argparse
import datetime
import json
import os
import time

import numpy as np

from . import datasets, plots
from .evaluation import (SEED, apply_temperature, calibration_metrics, choose_threshold,
                         classification_metrics, fit_temperature, release_gate, selective,
                         stratified_split)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CARD = os.path.join(HERE, "model_card.json")
MODES = ("INTER_LINEAR", "match_training")


def load_validation(folder, labels):
    items = datasets.class_folders(folder, labels)
    crops = [datasets.read_grey(p) for p, _ in items]
    y = np.array([labels.index(l) for _, l in items])
    return [p for p, _ in items], crops, y


def _round(d, n=4):
    if isinstance(d, dict):
        return {k: _round(v, n) for k, v in d.items()}
    if isinstance(d, list):
        return [_round(v, n) for v in d]
    if isinstance(d, float):
        return round(d, n)
    return d


def run(data, out, target_accuracy, min_coverage, write):
    from .emotion_service import EmotionService  # TensorFlow import is slow; keep it here

    t0 = time.time()
    svc = EmotionService()
    labels = svc.labels
    paths, crops, y = load_validation(data, labels)
    calib, test = stratified_split(y, 0.5, SEED)
    print("%d images (%d calibration, %d test)" % (len(y), len(calib), len(test)))

    raw = {}
    for mode in MODES:
        raw[mode] = svc.predict_crops(crops, mode)
        print("predicted with %s" % mode)

    # 1. resize mode, chosen on the calibration half only
    mode_scores = {m: classification_metrics(raw[m][calib], y[calib], labels)["macro_f1"] for m in MODES}
    mode = max(MODES, key=lambda m: mode_scores[m])
    p = raw[mode]

    # 2. temperature and threshold, fitted on the calibration half only
    T = fit_temperature(p[calib], y[calib])
    if not 0.06 < T < 19.0:
        print("WARNING: temperature %.2f is at the edge of the search range; check the labels and data." % T)
    cal = apply_temperature(p, T)
    thr = choose_threshold(cal[calib], y[calib], target_accuracy, min_coverage)

    # 3. report on the test half
    old_thr = float(svc.card.get("not_sure_threshold", 0.55))
    test_cls = classification_metrics(p[test], y[test], labels)
    before = calibration_metrics(p[test], y[test])
    after = calibration_metrics(cal[test], y[test])
    report = {
        "date": datetime.date.today().isoformat(),
        "model_file": svc.card["model_file"],
        "data": {"source": "Kaggle jonathanoheix/face-expression-recognition-dataset, validation folder",
                 "folder": os.path.relpath(os.path.abspath(data), ROOT), "n_images": int(len(y)),
                 "split": "stratified 50/50, seed %d" % SEED, "n_calibration": int(len(calib)),
                 "n_test": int(len(test))},
        "resize": {"chosen": mode, "macro_f1_on_calibration_half": mode_scores,
                   "test_half": {m: classification_metrics(raw[m][test], y[test], labels)["accuracy"]
                                 for m in MODES}},
        "temperature": T,
        "test": {
            "accuracy": test_cls["accuracy"], "macro_f1": test_cls["macro_f1"],
            "per_class": test_cls["per_class"], "confusion_matrix": test_cls["confusion_matrix"],
            "before_calibration": before, "after_calibration": after,
            "not_sure_old": selective(p[test], y[test], old_thr),
            "not_sure_new": selective(cal[test], y[test], thr["threshold"]),
        },
        "threshold_choice": thr,
        "seconds": round(time.time() - t0, 1),
    }
    current = (svc.card.get("evaluation") or {}).get("test")
    report["release_gate"] = release_gate({"macro_f1": test_cls["macro_f1"], "ece_after": after["ece"]},
                                          current)

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(_round(report), f, indent=1)
    with open(os.path.join(out, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"calibration": [os.path.relpath(paths[i], data) for i in calib],
                   "test": [os.path.relpath(paths[i], data) for i in test]}, f)
    plots.reliability_plot(p[test], cal[test], y[test], T, os.path.join(out, "reliability.png"))
    plots.coverage_plot(p[test], cal[test], y[test], thr["threshold"], old_thr,
                        os.path.join(out, "coverage.png"))
    plots.confusion_plot(test_cls["confusion_matrix"], labels, os.path.join(out, "confusion.png"))
    with open(os.path.join(out, "evaluation.md"), "w", encoding="utf-8") as f:
        f.write(summary_markdown(report))
    print(summary_markdown(report))

    if write:
        if not report["release_gate"]["release"]:
            print("Release gate FAILED: model_card.json not changed.")
            return report
        update_card(svc.card, report)
        print("model_card.json updated: temperature %.3f, threshold %.3f, resize %s"
              % (T, thr["threshold"], mode))
    return report


def update_card(card, report):
    card["temperature"] = round(report["temperature"], 4)
    card["temperature_note"] = ("Fitted by python -m emotion_ui.evaluate on the calibration half "
                                "(see evaluation below).")
    card["not_sure_threshold"] = report["threshold_choice"]["threshold"]
    card["input"]["resize"] = report["resize"]["chosen"]
    card["input"]["source_size"] = [48, 48]
    t = report["test"]
    card["evaluation"] = _round({
        "date": report["date"], "data": report["data"], "resize": report["resize"]["chosen"],
        "test": {"accuracy": t["accuracy"], "macro_f1": t["macro_f1"],
                 "ece_before": t["before_calibration"]["ece"], "ece_after": t["after_calibration"]["ece"],
                 "nll_before": t["before_calibration"]["nll"], "nll_after": t["after_calibration"]["nll"],
                 "per_class_recall": {c: v["recall"] for c, v in t["per_class"].items()},
                 "coverage_at_threshold": t["not_sure_new"]["coverage"],
                 "accuracy_when_sure": t["not_sure_new"]["accuracy_when_sure"]},
    })
    with open(CARD, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, ensure_ascii=False)
        f.write("\n")


def summary_markdown(r):
    t = r["test"]
    b, a = t["before_calibration"], t["after_calibration"]
    o, n = t["not_sure_old"], t["not_sure_new"]
    lines = [
        "## Model evaluation (%s)" % r["date"],
        "",
        "Data: %d validation images, split %s into %d calibration and %d test images."
        % (r["data"]["n_images"], r["data"]["split"], r["data"]["n_calibration"], r["data"]["n_test"]),
        "Resize mode chosen on the calibration half: **%s** (test-half accuracy: %s)."
        % (r["resize"]["chosen"], ", ".join("%s %.1f%%" % (m, 100 * v) for m, v in r["resize"]["test_half"].items())),
        "",
        "| Test half | Before calibration | After calibration |",
        "|---|---|---|",
        "| Accuracy | %.1f%% | %.1f%% (unchanged) |" % (100 * t["accuracy"], 100 * t["accuracy"]),
        "| Macro-F1 | %.3f | %.3f (unchanged) |" % (t["macro_f1"], t["macro_f1"]),
        "| Mean confidence | %.1f%% | %.1f%% |" % (100 * b["mean_confidence"], 100 * a["mean_confidence"]),
        "| Expected calibration error | %.3f | %.3f |" % (b["ece"], a["ece"]),
        "| Negative log-likelihood | %.3f | %.3f |" % (b["nll"], a["nll"]),
        "| Brier score | %.3f | %.3f |" % (b["brier"], a["brier"]),
        "",
        "Temperature T = %.3f (fitted on the calibration half; T > 1 means the raw scores were overconfident)."
        % r["temperature"],
        "",
        "| \"Not sure\" threshold | Answered | Accuracy when answered |",
        "|---|---|---|",
        "| Old: %.0f%% on raw scores | %.1f%% | %.1f%% |" % (100 * o["threshold"], 100 * o["coverage"], 100 * o["accuracy_when_sure"]),
        "| New: %.0f%% on calibrated scores (target %.0f%%) | %.1f%% | %.1f%% |"
        % (100 * n["threshold"], 100 * r["threshold_choice"]["target_accuracy"], 100 * n["coverage"],
           100 * n["accuracy_when_sure"]),
    ]
    if not r["threshold_choice"]["target_met"]:
        lines.append("The %.0f%% target could not be met while answering at least %.0f%% of scans on the "
                     "calibration half, so the threshold keeps %.0f%% of scans instead."
                     % (100 * r["threshold_choice"]["target_accuracy"], 100 * r["threshold_choice"]["min_coverage"],
                        100 * r["threshold_choice"]["min_coverage"]))
    lines += [
        "",
        "| Class | Recall | Precision | F1 | Test images |",
        "|---|---|---|---|---|",
    ]
    for c, v in t["per_class"].items():
        lines.append("| %s | %.1f%% | %.1f%% | %.3f | %d |" % (c, 100 * v["recall"], 100 * v["precision"], v["f1"], v["support"]))
    lines += ["", "Release gate: **%s**" % ("PASS" if r["release_gate"]["release"] else "BLOCK")]
    for c in r["release_gate"]["checks"]:
        lines.append("- %s: %s (%s)" % (c["check"], c["result"], c["detail"]))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="validation folder with one sub-folder per label")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "phase4", "eval"))
    ap.add_argument("--target-accuracy", type=float, default=0.70,
                    help="accuracy the answered scans should reach (default 0.70)")
    ap.add_argument("--min-coverage", type=float, default=0.25,
                    help="never answer fewer than this share of scans (default 0.25)")
    ap.add_argument("--write", action="store_true", help="update model_card.json if the release gate passes")
    a = ap.parse_args()
    run(a.data, a.out, a.target_accuracy, a.min_coverage, a.write)


if __name__ == "__main__":
    main()
