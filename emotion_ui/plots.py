"""Report figures for the evaluation and robustness runs (static PNGs for the Phase 4 doc)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluation import reliability, risk_coverage  # noqa: E402

BEFORE, AFTER = "#f47230", "#257de0"  # categorical slots 2 and 1
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b3b3b3")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def reliability_plot(raw, cal, labels, temperature, path, n_bins=15):
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=200)
    _style(ax)
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--", label="Perfect calibration")
    for probs, color, name in ((raw, BEFORE, "Before (T = 1)"), (cal, AFTER, "After (T = %.2f)" % temperature)):
        _, conf, acc, count = reliability(probs, labels, n_bins)
        keep = count >= 5
        ax.plot(conf[keep], acc[keep], color=color, linewidth=2, marker="o", markersize=5, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Model confidence", color=INK, fontsize=10)
    ax.set_ylabel("Accuracy", color=INK, fontsize=10)
    ax.set_title("Reliability on the held-out test half", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def coverage_plot(raw, cal, labels, chosen, old_threshold, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=200)
    _style(ax)
    for probs, color, name in ((raw, BEFORE, "Before calibration"), (cal, AFTER, "After calibration")):
        _, coverage, acc = risk_coverage(probs, labels)
        ax.plot(coverage, acc, color=color, linewidth=2, label=name)
    for probs, thr, color, name in ((raw, old_threshold, BEFORE, "old %.0f%%" % (100 * old_threshold)),
                                    (cal, chosen, AFTER, "new %.0f%%" % (100 * chosen))):
        keep = probs.max(axis=1) >= thr
        if keep.any():
            acc = (probs.argmax(axis=1)[keep] == labels[keep]).mean()
            ax.plot([keep.mean()], [acc], marker="o", markersize=8, color=color,
                    markeredgecolor="#ffffff", markeredgewidth=2, linestyle="none")
            right = keep.mean() > 0.6
            ax.annotate("“Not sure” below %s" % name, (keep.mean(), acc), textcoords="offset points",
                        xytext=(-8 if right else 8, 8), ha="right" if right else "left", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of scans answered (coverage)", color=INK, fontsize=10)
    ax.set_ylabel("Accuracy of answered scans", color=INK, fontsize=10)
    ax.set_title("Accuracy vs. how often the page answers", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion_plot(cm, class_names, path):
    cm = np.asarray(cm, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=200)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right", fontsize=9, color=INK)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=9, color=INK)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, "%.0f" % (100 * norm[i, j]), ha="center", va="center", fontsize=8,
                    color="#ffffff" if norm[i, j] > 0.55 else INK)
    ax.set_xlabel("Predicted", color=INK, fontsize=10)
    ax.set_ylabel("True", color=INK, fontsize=10)
    ax.set_title("Confusion matrix, test half (% of each true class)", color=INK, fontsize=11, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def condition_plot(rows, xlabels, title, path):
    """Accuracy and face-detection rate across ordered conditions (angles or lighting)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=200)
    _style(ax)
    x = np.arange(len(rows))
    acc = [r["accuracy"] if r["accuracy"] == r["accuracy"] else np.nan for r in rows]
    det = [r["face_found"] for r in rows]
    ax.plot(x, det, color="#999999", linewidth=2, marker="s", markersize=5, label="Face found")
    ax.plot(x, acc, color=AFTER, linewidth=2, marker="o", markersize=6, label="Accuracy (faces found)")
    ax.set_xticks(x, xlabels, fontsize=9, color=INK)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Rate", color=INK, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
