"""New-face robustness tests through the full pipeline (face detection -> preprocess -> classify -> calibrate).

Usage (from the repository root):

    python -m emotion_ui.robustness --jaffe data/jaffe --kdef data/KDEF
    python -m emotion_ui.robustness --jaffe data/jaffe --photos data/photos   # photos/<condition>/<label>/*.jpg

Reports, per condition: images, share with a face found, accuracy and macro-F1 on the faces found,
calibration error, and how often the page would say "Not sure". Uses the temperature, threshold and
resize mode stored in model_card.json, so run emotion_ui.evaluate --write first.
"""
import argparse
import json
import os
import time

import numpy as np

from . import datasets, plots
from .evaluation import apply_temperature, calibration_metrics, classification_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GAMMAS = (0.5, 1.0, 2.0, 3.0)  # < 1 brighter, > 1 darker


def score(svc, items, mode=None, transform=None):
    """items: [(path, label)]. Images are read one at a time, so large sets fit in memory."""
    labels = svc.labels
    imgs = (transform(datasets.read_bgr(p)) if transform else datasets.read_bgr(p) for p, _ in items)
    y_all = np.array([labels.index(l) for _, l in items])
    raw, found = svc.predict_images(imgs, mode)
    y = y_all[found]
    row = {"n": len(items), "faces": int(found.sum()), "face_found": float(found.mean()) if len(items) else 0.0}
    if found.sum() == 0:
        row.update(accuracy=float("nan"), macro_f1=float("nan"), ece=float("nan"), not_sure_rate=float("nan"),
                   mean_confidence=float("nan"), accuracy_when_sure=float("nan"))
        return row
    cal = apply_temperature(raw, svc.temperature)
    cls = classification_metrics(cal, y, labels)
    cm = calibration_metrics(cal, y)
    sure = cal.max(axis=1) >= svc.threshold
    row.update(accuracy=cls["accuracy"], macro_f1=cls["macro_f1"], ece=cm["ece"],
               mean_confidence=cm["mean_confidence"], not_sure_rate=float(1 - sure.mean()),
               accuracy_when_sure=float((cal.argmax(1)[sure] == y[sure]).mean()) if sure.any() else float("nan"),
               recall={c: v["recall"] for c, v in cls["per_class"].items() if v["support"]})
    return row


def run(args):
    from .emotion_service import EmotionService

    t0 = time.time()
    svc = EmotionService()
    print("detector %s, resize %s, T %.3f, threshold %.2f" % (svc.detector.name, svc.resize_mode,
                                                               svc.temperature, svc.threshold))
    results = {"settings": {"detector": svc.detector.name, "resize": svc.resize_mode,
                            "temperature": svc.temperature, "not_sure_threshold": svc.threshold},
               "conditions": []}

    def add(group, condition, items, mode=None, transform=None):
        row = score(svc, items, mode, transform)
        row.update(group=group, condition=condition)
        results["conditions"].append(row)
        print("%-10s %-24s n=%-4d face %5.1f%%  acc %5.1f%%  not sure %5.1f%%" % (
            group, condition, row["n"], 100 * row["face_found"], 100 * row["accuracy"], 100 * row["not_sure_rate"]))
        return row

    frontal = []
    if args.jaffe:
        jaffe = datasets.jaffe(args.jaffe)
        add("JAFFE", "frontal", jaffe)
        frontal += jaffe
    if args.kdef:
        kd = datasets.kdef(args.kdef)
        angle_rows = []
        for angle in datasets.ANGLE_ORDER:
            subset = [(p, e) for p, e, a in kd if a == angle]
            angle_rows.append(add("KDEF", angle, subset))
            if angle == "straight":
                frontal += subset
        plots.condition_plot(angle_rows, [a.replace(" ", "\n") for a in datasets.ANGLE_ORDER],
                             "KDEF by camera angle", os.path.join(args.out, "robustness_angle.png"))
    if frontal:
        light_rows = [add("Lighting", "gamma %.1f" % g, frontal, transform=lambda im, g=g: datasets.gamma(im, g))
                      for g in GAMMAS]
        plots.condition_plot(light_rows, ["%.1f\n%s" % (g, "brighter" if g < 1 else "darker" if g > 1 else "original")
                                          for g in GAMMAS],
                             "Simulated lighting on frontal faces (gamma)",
                             os.path.join(args.out, "robustness_lighting.png"))
        # AC1: which resize matches the model best on real, higher-resolution faces?
        for mode in ("INTER_LINEAR", "match_training"):
            add("Resize", mode, frontal, mode)
    if args.photos:
        groups = {}
        for p, label, cond in datasets.photos(args.photos, svc.labels):
            groups.setdefault(cond, []).append((p, label))
        for cond, items in groups.items():
            add("Photos", cond, items)

    results["seconds"] = round(time.time() - t0, 1)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "robustness.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=float)
    md = summary_markdown(results)
    with open(os.path.join(args.out, "robustness.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return results


def _pct(v):
    return "n/a" if v != v else "%.1f%%" % (100 * v)


def summary_markdown(r):
    s = r["settings"]
    lines = ["## Robustness on new faces",
             "",
             "Full pipeline: %s face detector, %s resize, T = %.3f, \"Not sure\" below %.0f%%."
             % (s["detector"], s["resize"], s["temperature"], 100 * s["not_sure_threshold"]),
             "",
             "| Set | Condition | Images | Face found | Accuracy | Macro-F1 | \"Not sure\" | Accuracy when sure |",
             "|---|---|---|---|---|---|---|---|"]
    for c in r["conditions"]:
        lines.append("| %s | %s | %d | %s | %s | %s | %s | %s |" % (
            c["group"], c["condition"], c["n"], _pct(c["face_found"]), _pct(c["accuracy"]),
            "n/a" if c["macro_f1"] != c["macro_f1"] else "%.3f" % c["macro_f1"],
            _pct(c["not_sure_rate"]), _pct(c["accuracy_when_sure"])))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jaffe", help="folder with the JAFFE .tiff files")
    ap.add_argument("--kdef", help="KDEF folder (KDEF/AF01/AF01ANS.JPG ...)")
    ap.add_argument("--photos", help="your own photos: <condition>/<label>/<image>")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "phase4", "eval"))
    a = ap.parse_args()
    if not (a.jaffe or a.kdef or a.photos):
        ap.error("give at least one of --jaffe, --kdef, --photos")
    os.makedirs(a.out, exist_ok=True)
    run(a)


if __name__ == "__main__":
    main()
