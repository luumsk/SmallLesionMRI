"""Summary figure: gain of CATMIL over DiceCE and its cost in false positives, in all four analyses.

Reads the saved paired differences (no new statistics): <tag>_bootstrap.csv of eval_predictions.py
for the cross-validations (patient-level bootstrap) and cat_contribution_twolevel.csv for the test
sets (two-level bootstrap). Filled markers: no filter; open markers: size filter of the paper
(5 voxels on MSLesSeg, 20 voxels on 3D-MR-MS).

  python analysis/revision/plot_summary_gain.py <out.pdf> [results/revision_2027-01]
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROWS = [("MSLesSeg\ncross-validation, $n$ = 47", "ms_oof_pg", "_pp5"),
        ("MSLesSeg\ntest set, $n$ = 6", "MSLesSeg", "_pp5"),
        ("3D-MR-MS\ncross-validation, $n$ = 24", "lj_oof", "_pp20"),
        ("3D-MR-MS\ntest set, $n$ = 6", "3D-MR-MS", "_pp20")]
PANELS = [("small_recall_mm3", "(a) Small lesions found", "Difference in recall", "#2a78d6"),
          ("small_cov50_mm3", "(b) Small lesions $\\geq$50% covered", "Difference in share of lesions", "#2a78d6"),
          ("fp_components", "(c) Cost: extra false positives", "Extra components per scan (log scale)", "#eb6834")]
INK, MUTED, GRID = "#222222", "#555555", "#dddddd"


def difference(folder, source, metric):
    if source in ("MSLesSeg", "3D-MR-MS"):
        d = pd.read_csv(os.path.join(folder, "cat_contribution_twolevel.csv"))
        r = d[(d.dataset == source) & (d.reference == "DiceCE") & (d.metric == metric)]
        cols = ["delta", "ci_low", "ci_high"]
    else:
        d = pd.read_csv(os.path.join(folder, f"{source}_bootstrap.csv"))
        r = d[(d.comparison == "CATMIL - DiceCE") & (d.metric == metric)]
        cols = ["diff", "ci_lo", "ci_hi"]
    assert len(r) == 1, (source, metric, len(r))
    return r.iloc[0][cols].astype(float).tolist()


def main(out, folder):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "ytick.color": INK, "xtick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True)
    for ax, (metric, title, label, colour) in zip(axes, PANELS):
        log = metric == "fp_components"
        for i, (_, source, suffix) in enumerate(ROWS):
            for sfx, dy, face in (("", -0.13, colour), (suffix, 0.13, "white")):
                d, lo, hi = difference(folder, source, metric + sfx)
                ax.plot([lo, hi], [i + dy] * 2, color=colour, lw=1.6, solid_capstyle="round", zorder=2)
                ax.plot(d, i + dy, "o", ms=6, mfc=face, mec=colour, mew=1.4, zorder=3)
                ax.annotate(f"+{d:.1f}" if log else f"+{d:.3f}", (d, i + dy), xytext=(0, -4.5 if sfx else 4.5),
                            textcoords="offset points", ha="center", va="top" if sfx else "bottom", fontsize=7)
        if log:
            ax.set_xscale("log")
            ax.set_xlim(0.4, 500)
            ax.set_xticks([1, 10, 100], ["1", "10", "100"])
            ax.minorticks_off()
        else:
            ax.axvline(0, color=MUTED, lw=1, zorder=1)
            ax.set_xlim(-0.02, 0.17)
            ax.set_xticks([0, 0.05, 0.10, 0.15], ["0", "0.05", "0.10", "0.15"])
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel(label, fontsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axhline(1.5, color=GRID, lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(ROWS)), [r[0] for r in ROWS], fontsize=8.5)
    axes[0].set_ylim(len(ROWS) - 0.5, -0.65)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, mfc=f, mec=MUTED, mew=1.4) for f in (MUTED, "white")]
    fig.legend(handles, ["No filter", "With the size filter"], loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "results/revision_2027-01")
