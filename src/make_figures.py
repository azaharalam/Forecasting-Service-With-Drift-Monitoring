"""
Figures and tables for the paper, from the outputs of pretrain.py and
run_experiments.py.

    python src/make_figures.py --ckpt "our prior=checkpoints/ours.pt" \
                               --ckpt "original prior=checkpoints/nanotabpfn.pt"

Writes to results/:
  fig3_pretraining.pdf      loss vs step (single column)
  fig4_training_size.pdf    ROC AUC and accuracy vs training size (double column)
  fig5_auc_vs_runtime.pdf   ROC AUC vs runtime (single column)
  table1_datasets.tex       dataset list
  table2_results.tex        ROC AUC mean +- std per dataset and model, best in bold
  summary.csv               mean metrics per model and training fraction
(PNG copies are saved next to each PDF for slides.)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# IEEE papers use Times; STIX is a free Times-compatible font that ships with matplotlib
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8, "axes.titleweight": "bold",
                     "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
ONE_COL, TWO_COL = 3.5, 7.16
OUT = Path("results")
RESULTS = "results/results.csv"

STYLE = {  # fixed colour and marker per model across all figures
    "TabPFN v2": ("#1b9e77", "s"),
    "CatBoost": ("#d95f02", "^"),
    "Random Forest": ("#7570b3", "D"),
    "Logistic Regression": ("#e7298a", "v"),
}
NANO_COLORS = ["#1f4e9c", "#66a61e", "#a6761d"]


def style(model, nano_models):
    if model in STYLE:
        return STYLE[model]
    return NANO_COLORS[nano_models.index(model) % len(NANO_COLORS)], "o"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_pretraining(ckpts):
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.3))
    for i, (name, path) in enumerate(ckpts.items()):
        losses = np.array(torch.load(path, map_location="cpu")["losses"])
        w = max(1, len(losses) // 40)
        smooth = np.convolve(losses, np.ones(w) / w, mode="valid")
        c = NANO_COLORS[i % len(NANO_COLORS)]
        ax.plot(losses, color=c, alpha=0.15, lw=0.6)
        ax.plot(np.arange(w - 1, len(losses)), smooth, color=c, label=name)
    ax.axhline(np.log(2), color="gray", ls="--", lw=0.8, label="Random guess")
    ax.set(title="Pre-training loss", xlabel="Pre-training step", ylabel="Cross-entropy loss")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    ax.grid(alpha=0.3)
    save(fig, "fig3_pretraining")


def per_fold_means(df, metric):
    """Average over datasets within each (model, fraction, fold)."""
    return df.groupby(["model", "fraction", "fold"])[metric].mean().reset_index()


def fig_training_size(df, models, nano):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.3))
    for ax, metric, label in [(axes[0], "roc_auc", "ROC AUC"), (axes[1], "accuracy", "Accuracy")]:
        g = per_fold_means(df, metric).groupby(["model", "fraction"])[metric].agg(["mean", "std"])
        for i, m in enumerate(models):
            if m not in g.index.get_level_values(0):
                continue
            s = g.loc[m]
            c, mk = style(m, nano)
            offset = (i - (len(models) - 1) / 2) * 1.5  # small shift so error bars don't overlap
            ax.errorbar(s.index * 100 + offset, s["mean"], yerr=s["std"], color=c, marker=mk,
                        ms=4, capsize=2, lw=1.2, label=m)
        ax.set(title=f"{label} vs. training size", xlabel="Training data used (%)", ylabel=f"Mean {label}",
               xticks=sorted(df.fraction.unique() * 100))
        ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.2))
    save(fig, "fig4_training_size")


def fig_runtime(df, models, nano):
    full = df[df.fraction == df.fraction.max()]
    g = full.groupby("model")[["roc_auc", "total_s"]].mean()
    timing = Path(RESULTS).parent / "timing.csv"
    if timing.exists():  # clean median timings from time_models.py
        g["total_s"] = pd.read_csv(timing).groupby("model")["median_s"].mean()
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
    for m in models:
        if m not in g.index:
            continue
        c, mk = style(m, nano)
        ax.scatter(g.loc[m, "total_s"], g.loc[m, "roc_auc"], color=c, marker=mk, s=40, label=m)
    ax.set_xscale("log")
    ax.set(title="ROC AUC vs. runtime", xlabel="Fit + predict time per split (s)", ylabel="Mean ROC AUC")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.3, which="both")
    save(fig, "fig5_auc_vs_runtime")


def latex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def table_datasets(info):
    limit = int(info["feature_limit"].iloc[0]) if "feature_limit" in info else 10
    cols = ["name", "suite", "openml_dataset", "features", "minority_pct"]
    head = ["Dataset", "Suite", "OpenML ID", "Features", "Minority (\\%)"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Benchmark datasets. All are binary with at most " + str(limit)
             + r" features and are subsampled to 200 rows.}",
             r"\label{tab:datasets}", r"\begin{tabular}{llrrr}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    for _, r in info[[c for c in cols if c in info]].iterrows():
        lines.append(" & ".join(latex_escape(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table1_datasets.tex").write_text("\n".join(lines))


def table_results(df, models):
    full = df[df.fraction == df.fraction.max()]
    g = full.groupby(["dataset", "model"])["roc_auc"].agg(["mean", "std"]).reset_index()
    mean = g.pivot(index="dataset", columns="model", values="mean")[models]
    std = g.pivot(index="dataset", columns="model", values="std")[models]
    ranks = mean.rank(axis=1, ascending=False).mean()

    short = {m: m.replace("nanoTabPFN", "nano").replace("Logistic Regression", "Log. Reg.")
             .replace("Random Forest", "RF") for m in models}
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{ROC AUC (mean $\pm$ std over 5 folds, 100\% training data). Best per dataset in bold.}",
             r"\label{tab:results}", r"\begin{tabular}{l" + "c" * len(models) + "}", r"\toprule",
             "Dataset & " + " & ".join(latex_escape(short[m]) for m in models) + r" \\", r"\midrule"]
    for d in mean.index:
        best = mean.loc[d].max()
        cells = []
        for m in models:
            c = f"{mean.loc[d, m]:.3f} $\\pm$ {std.loc[d, m]:.3f}"
            cells.append(r"\textbf{" + c + "}" if np.isclose(mean.loc[d, m], best) else c)
        lines.append(latex_escape(d) + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append("Mean & " + " & ".join(f"{mean[m].mean():.3f}" for m in models) + r" \\")
    lines.append("Avg. rank & " + " & ".join(f"{ranks[m]:.2f}" for m in models) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "table2_results.tex").write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/results.csv")
    p.add_argument("--ckpt", action="append", default=[], help='"label=checkpoint_path"')
    a = p.parse_args()
    global RESULTS
    RESULTS = a.results
    OUT.mkdir(exist_ok=True)

    ckpts = dict(s.split("=", 1) for s in a.ckpt)
    if ckpts:
        fig_pretraining(ckpts)

    df = pd.read_csv(a.results)
    present = list(dict.fromkeys(df.model))
    nano = [m for m in present if m.startswith("nanoTabPFN")]
    models = nano + [m for m in STYLE if m in present]

    fig_training_size(df, models, nano)
    fig_runtime(df, models, nano)
    table_datasets(pd.read_csv(Path(a.results).parent / "datasets.csv"))
    table_results(df, models)

    summary = df.groupby(["model", "fraction"])[["roc_auc", "accuracy", "log_loss", "total_s"]].mean()
    summary.round(4).to_csv(OUT / "summary.csv")
    print(summary.round(3).to_string())
    print(f"\nFigures and tables written to {OUT}/")


if __name__ == "__main__":
    main()
