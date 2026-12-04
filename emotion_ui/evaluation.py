"""Metrics, temperature scaling and the release gate for the emotion model (UC-N14, QA4).

Pure NumPy so it can be tested without TensorFlow. Probabilities are (n, k) arrays of softmax
outputs; labels are integer class indices.
"""
import math

import numpy as np

SEED = 42


def apply_temperature(probs, temperature):
    """Same operation as EmotionService.calibrate: log-probabilities divided by T, re-normalised."""
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / float(temperature)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def nll(probs, labels):
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def brier(probs, labels):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def reliability(probs, labels, n_bins=15):
    """Top-label reliability bins: (bin edges, confidence per bin, accuracy per bin, count per bin)."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct.astype(float), minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return edges, conf_sum / count, acc_sum / count, count


def ece(probs, labels, n_bins=15):
    """Expected calibration error of the top-label confidence (equal-width bins)."""
    _, conf, acc, count = reliability(probs, labels, n_bins)
    keep = count > 0
    return float((count[keep] / count.sum() * np.abs(acc[keep] - conf[keep])).sum())


def confusion_matrix(labels, preds, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (labels, preds), 1)
    return m


def classification_metrics(probs, labels, class_names):
    k = len(class_names)
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(labels, preds, k)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(support > 0, tp / support, 0.0)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    present = support > 0
    return {
        "n": int(len(labels)),
        "accuracy": float((preds == labels).mean()) if len(labels) else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "per_class": {c: {"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4),
                          "f1": round(float(f1[i]), 4), "support": int(support[i])}
                      for i, c in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
    }


def calibration_metrics(probs, labels, n_bins=15):
    return {"nll": nll(probs, labels), "ece": ece(probs, labels, n_bins), "brier": brier(probs, labels),
            "mean_confidence": float(probs.max(axis=1).mean())}


def fit_temperature(probs, labels, lo=0.05, hi=20.0, iters=80):
    """Temperature that minimises NLL on held-out data (Guo et al., 2017).

    NLL is unimodal in log T for this family, so a golden-section search on log T is enough.
    """
    a, b = math.log(lo), math.log(hi)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc = nll(apply_temperature(probs, math.exp(c)), labels)
    fd = nll(apply_temperature(probs, math.exp(d)), labels)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(apply_temperature(probs, math.exp(c)), labels)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(apply_temperature(probs, math.exp(d)), labels)
    return float(math.exp((a + b) / 2))


def risk_coverage(probs, labels):
    """Accuracy of the accepted predictions as the confidence threshold rises."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    coverage = np.arange(1, len(order) + 1) / len(order)
    return conf[order], coverage, cum_acc


def selective(probs, labels, threshold):
    """Coverage and accuracy when predictions below the threshold are answered with "Not sure"."""
    conf = probs.max(axis=1)
    keep = conf >= threshold
    acc = float((probs.argmax(axis=1)[keep] == labels[keep]).mean()) if keep.any() else float("nan")
    return {"threshold": float(threshold), "coverage": float(keep.mean()), "accuracy_when_sure": acc,
            "not_sure_rate": float(1 - keep.mean())}


def choose_threshold(probs, labels, target_accuracy=0.70, min_coverage=0.25):
    """Lowest confidence threshold whose accepted predictions reach the target accuracy.

    Chosen on the calibration half only. If the target cannot be met while keeping at least
    min_coverage of the scans, the threshold that keeps min_coverage is returned instead.
    """
    conf_sorted, coverage, cum_acc = risk_coverage(probs, labels)
    ok = np.where((cum_acc >= target_accuracy) & (coverage >= min_coverage))[0]
    if len(ok):
        i = ok[-1]  # largest coverage that still meets the target
        met = True
    else:
        i = max(int(math.ceil(min_coverage * len(coverage))) - 1, 0)
        met = False
    return {"threshold": float(round(conf_sorted[i], 3)), "target_accuracy": target_accuracy,
            "min_coverage": min_coverage, "target_met": met}


def stratified_split(labels, frac=0.5, seed=SEED):
    """Disjoint index arrays (first, second) with the same class proportions."""
    rng = np.random.default_rng(seed)
    first, second = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        cut = int(round(len(idx) * frac))
        first.extend(idx[:cut])
        second.extend(idx[cut:])
    return np.sort(np.array(first, dtype=int)), np.sort(np.array(second, dtype=int))


def release_gate(candidate, current, ece_target=0.05):
    """UC-N14: release only if macro-F1 is not worse than the current model (Phase 3, QA4).

    `candidate` and `current` hold "macro_f1"; `candidate` also holds "ece_after".
    With no stored evaluation for the current model, this run becomes the baseline.
    """
    checks = []
    if current is None or current.get("macro_f1") is None:
        checks.append({"check": "macro-F1 not worse than current model", "result": "BASELINE",
                       "detail": "no stored evaluation; this run becomes the baseline"})
        blocking_ok = True
    else:
        ok = candidate["macro_f1"] >= current["macro_f1"] - 1e-9
        checks.append({"check": "macro-F1 not worse than current model", "result": "PASS" if ok else "FAIL",
                       "detail": "%.4f vs %.4f" % (candidate["macro_f1"], current["macro_f1"])})
        blocking_ok = ok
    ece_ok = candidate["ece_after"] <= ece_target
    checks.append({"check": "calibration error <= %.2f (QA4 target)" % ece_target,
                   "result": "PASS" if ece_ok else "MISS", "detail": "%.4f" % candidate["ece_after"]})
    return {"release": bool(blocking_ok), "checks": checks}
