import cblind as cb
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Plot benchmark")
    parser.add_argument(
        "--results_dir", 
        type=str, 
        default="results",
        help="location of zeus results file",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="plots",
        help="directory to save plots in",
    )
    parser.add_argument("--reference", action="store_true",
        help="use the published results in reference_results/")
    return parser.parse_args()

args = parse_args()
os.makedirs(args.out, exist_ok=True)
if args.reference:
    args.results_dir="reference_results"

plt.rcParams.update({"font.size": 16})
plt.rcParams.update({"axes.titlesize": 20})
plt.rcParams["font.family"] = "serif"
uparrow = "\u2191"

names = [
    "Inference",
    "Oracle (1%)",
    "Oracle (10%)",
    "BN",
    "Tent",
    "ETA",
    "EATA",
    "SAR",
    "LAME",
    "FOA",
    "L-TTA",
]
colors, _ = cb.Colorplots().cblind(11)

# name, color, marker
STYLE = {
    "tent": ("Tent", colors[3], "o"),
    "eta": ("ETA", colors[4], "o"),
    "eata": ("EATA", colors[5], "o"),
    "sar": ("SAR", colors[6], "o"),
    "lame": ("LAME", colors[7], "d"),
    "foa": ("FOA", colors[8], "d"),
    "bn": ("BN", colors[10], "d"),
    "ltta": ("L-TTA", colors[9], "^"),
    "baseline": ("Inference", colors[0], "s"),
    "oracle_0.1": ("Oracle (10%)", colors[1], "s"),
    "oracle_0.01": ("Oracle (1%)", colors[2], "s"),
}


def summarize(df, model):
    """One point per distinct schedule (method, C), averaged over seeds.
    Different betas that give the same C are the same run, so drop duplicates."""
    d = df[(df.model == model) & (df.setting == "episodic")]
    d = d.drop_duplicates(["method", "C", "seed"])
    g = (
        d.groupby(["method", "C"])
        .agg(
            acc=("acc", "mean"),
            std=("acc", "std"),
            energy=("energy", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    g[["acc", "std"]] *= 100
    return g


models = ["resnet50", "vit"]
data = pd.read_csv(f"{args.results_dir}/energy_bounded.csv")
data = data[data["method"] != "come"]
fig, axes = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
for i, model in enumerate(models):
    g = summarize(data, model)
    for m, d in g.groupby("method"):
        name, color, marker = STYLE.get(m, (m, "k", "o"))
        d = d.sort_values("energy")
        x = d.energy
        y = d.acc
        if m == "baseline":
            axes[i].scatter(
                x, y, s=150, color="black", marker="s", label="No Adaptation", zorder=0
            )
        elif m == "bn":
            axes[i].scatter(
                x,
                y,
                s=150,
                color="black",
                marker="d",
                label="No Backpropagation",
                zorder=0,
            )
        elif m == "eata":
            axes[i].scatter(
                x,
                y,
                s=150,
                color="black",
                marker="o",
                label="Normalization Backpropagation",
                zorder=0,
            )
        elif m == "ltta":
            axes[i].scatter(
                x,
                y,
                s=150,
                color="black",
                marker="^",
                label="Subset Backpropagation",
                zorder=0,
            )
        axes[i].scatter(
            x,
            y,
            s=150,
            label=name,
            marker=marker,
            color=color,
            edgecolor="k",
            linewidth=0.5,
        )
        axes[i].errorbar(
            x,
            y,
            yerr=d["std"].fillna(0),
            color=color,
            marker=marker,
            alpha=0.5,
            zorder=0,
            capsize=2,
            linewidth=1.0,
        )

        axes[i].set_xscale("log")
        ticks = [1, 1.5, 2, 3, 4, 6, 14]
        axes[i].set_xticks(ticks)
        axes[i].set_xticklabels([f"{t:g}×" for t in ticks])
        axes[i].set_xlim(0.95, 15)
        axes[i].set_xlabel("Relative energy (× plain inference)")
        axes[i].set_ylabel("ImageNet-C Acc (%)")
        axes[i].grid(True, ls=":", alpha=0.5)
        for s in ("top", "right"):
            axes[i].spines[s].set_visible(False)

        groups = {}
        methods = {}
        group_labels = {
            "No Adaptation",
            "No Backpropagation",
            "Normalization Backpropagation",
            "Subset Backpropagation",
        }
        for ax in axes.flat:
            handles, labels = ax.get_legend_handles_labels()
            for h, l in zip(handles, labels):
                if l in group_labels:
                    groups.setdefault(l, h)
                else:
                    methods.setdefault(l, h)  # keep first handle seen for each label

        for leg in list(fig.legends):
            leg.remove()
        for ax in axes.flat:
            if ax.get_legend() is not None:
                ax.get_legend().remove()

        fig.legend(
            methods.values(),
            methods.keys(),
            title="Method",
            loc="center left",
            bbox_to_anchor=(0.92, 0.65),
        )
        fig.legend(
            groups.values(),
            groups.keys(),
            title="Group",
            loc="upper left",
            bbox_to_anchor=(0.69, 0.4),
        )
        for leg in list(fig.legends):
            leg._legend_box.align = "left"
axes[0].set_xlabel("")
axes[0].set_xticks([])
axes[1].set_xticks([1, 1.25, 1.5, 2, 3, 4, 6, 14])
axes[0].set_title("ResNet-50")
axes[1].set_title("ViT-B")
fig.savefig(f"{args.out}/fig6_bounds.png", dpi=200, bbox_inches="tight")
print(f"Saved plot to {args.out}/")


def energy_to_reach(energies, accs, target):
    order = np.argsort(energies)
    e, a = np.asarray(energies)[order], np.asarray(accs)[order]
    for i in range(len(a)):
        if a[i] >= target:
            if i == 0 or a[i - 1] >= target:
                return float(e[i])
            f = (target - a[i - 1]) / (a[i] - a[i - 1])
            return float(e[i - 1] + f * (e[i] - e[i - 1]))
    return float("nan")


def equal_accuracy_table(g, source_acc, targets, methods):
    rows = {}
    for m in methods:
        d = g[g.method == m].sort_values("energy")
        e = [1.0] + d["energy"].tolist()  # anchor: source model at 1x
        a = [source_acc] + d["acc"].tolist()  # same units as g (percent)
        a = np.maximum.accumulate(
            a
        ).tolist()  # best accuracy reachable at <= this energy
        rows[m] = [energy_to_reach(e, a, t) for t in targets]
    return pd.DataFrame(rows, index=[f"{t:.1f}%" for t in targets]).T

### Below is the code for generating Table 4 results

g_resnet = summarize(data, "resnet50")
g_vit = summarize(data, "vit")
resnet_table = equal_accuracy_table(
    g_resnet,
    source_acc=27.78,
    targets=[33, 35, 37, 39],
    methods=["bn", "tent", "eta", "eata", "sar", "ltta", "oracle_0.1", "oracle_0.01"],
)
vit_table = equal_accuracy_table(
    g_vit,
    source_acc=55.52,
    targets=[59, 62, 65, 67],
    methods=["tent", "eta", "eata", "sar", "foa", "oracle_0.1", "oracle_0.01"],
)
