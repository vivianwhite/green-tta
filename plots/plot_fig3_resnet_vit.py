import argparse
import pickle
import os

import cblind as cb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Plot benchmark")
    parser.add_argument(
        "--results_dir", 
        type=str, 
        default="results",
        help="location of benchmark results files",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="plots",
        help="directory to save pots in",
    )
    parser.add_argument("--reference", action="store_true",
        help="use the published results in reference_results/")
    return parser.parse_args()

def pareto_frontier(energy, acc):
    """Indices of non-dominated points (minimize energy, maximize accuracy)."""
    keep, best = [], -np.inf
    for i in np.argsort(energy, kind="stable"):
        if acc[i] > best:  # strictly better than every cheaper point
            keep.append(i)
            best = acc[i]
    return keep


def draw_frontier(ax, df, exclude_prefix="oracle", staircase=True):
    pool = df[~df["method"].str.startswith(exclude_prefix)]  # deployable methods only
    idx = pareto_frontier(pool["energy_wh"].to_numpy(), pool["acc_mean"].to_numpy())
    front = pool.iloc[idx].sort_values("energy_wh")

    x, y = front["energy_wh"].to_numpy(), front["acc_mean"].to_numpy()
    if staircase:
        # hold the last frontier accuracy out to the right edge of the axis
        x = np.append(x, ax.get_xlim()[1])
        y = np.append(y, y[-1])
        ax.step(x, y, where="post", color="0.4", ls="--", lw=1, zorder=1)
    else:
        ax.plot(x, y, color="0.4", ls="--", lw=1, zorder=1)
    return front["method"].tolist()  # handy for sanity checks / the caption

args = parse_args()
os.makedirs(args.out, exist_ok=True)
if args.reference:
    args.results_dir="reference_results"

plt.rcParams.update({"font.size": 16})
plt.rcParams.update({"axes.titlesize": 21})
plt.rcParams["font.family"] = "serif"
uparrow = "\u2191"
rightarrow = "\u2192"

models = ["resnet50", "vit"]
model_names = ["ResNet-50", "ViT-B"]
setting_names = ["episodic", "continual"]

methods = [
    "baseline",
    "oracle_0.1",
    "oracle_0.01",
    "tent",
    "eta",
    "eata",
    "sar",
    "lame",
    "foa",
    "ltta",
    "bn",
]
names = [
    "Inference",
    "Oracle (10%)",
    "Oracle (1%)",
    "Tent",
    "ETA",
    "EATA",
    "SAR",
    "LAME",
    "FOA",
    "L-TTA",
    "BN",
]
colors, _ = cb.Colorplots().cblind(11)
style = {}
for idx, method in enumerate(methods):
    if method == "baseline" or "oracle" in method:
        marker = "s"
    elif method in ["tent", "eta", "eata", "sar"]:
        marker = "o"
    elif method in ["lame", "foa", "bn"]:
        marker = "d"
    elif method == "ltta":
        marker = "^"
    style[method] = (names[idx], colors[idx], marker)
pickle.dump(style, open(f"{args.out}/style.pkl", "wb"))
fig, axs = plt.subplots(2, 2, figsize=(10, 8))
axs[0, 0].sharex(axs[0, 1])
axs[1, 1].sharex(axs[1, 0])
axs[0, 0].sharey(axs[0, 1])
axs[1, 1].sharey(axs[1, 0])
for j, model in enumerate(models):
    for i, setting in enumerate(["episodic", "continual"]):
        data = pd.read_csv(f"{args.results_dir}/benchmark/{setting}_agg_log.csv")

        data_model = data[data["model"] == model]
        data_model = data_model[data_model["method"] != "gold"]
        data_model = data_model[data_model["method"] != "come"]
        data_filtered = data_model[data_model["seed"] != 0]

        acc_results = (
            data_filtered.groupby("method")["avg acc"]
            .agg(["mean", "std"])
            .reset_index()
        )
        acc_results.columns = ["method", "acc_mean", "acc_std"]

        kwh_results = (
            data_filtered.groupby("method")["avg kwh"]
            .agg(["mean", "std"])
            .reset_index()
        )
        kwh_results.columns = ["method", "kwh_mean", "kwh_std"]

        final_results = pd.merge(acc_results, kwh_results, on="method")
        final_results["energy_wh"] = final_results["kwh_mean"] * 1000
        final_results["energy_wh_std"] = final_results["kwh_std"] * 1000
        for _, row in final_results.iterrows():
            m = row["method"]
            x, y = row["energy_wh"], row["acc_mean"]
            xerr, yerr = row["energy_wh_std"], row["acc_std"]
            label_name, color, marker = style[m]
            if m == "baseline":
                axs[j][i].scatter(
                    x,
                    y,
                    s=150,
                    color="black",
                    marker="s",
                    label="No Adaptation",
                    zorder=0,
                )
            elif m == "bn":
                axs[j][i].scatter(
                    x,
                    y,
                    s=150,
                    color="black",
                    marker="d",
                    label="No Backpropagation",
                    zorder=0,
                )
            elif m == "eata":
                axs[j][i].scatter(
                    x,
                    y,
                    s=150,
                    color="black",
                    marker="o",
                    label="Normalization Backpropagation",
                    zorder=0,
                )
            elif m == "ltta":
                axs[j][i].scatter(
                    x,
                    y,
                    s=150,
                    color="black",
                    marker="^",
                    label="Subset Backpropagation",
                    zorder=0,
                )
            axs[j][i].scatter(
                x,
                y,
                s=150,
                color=color,
                marker=marker,
                label=label_name,
                edgecolor="k",
                linewidth=0.5,
            )
            on_front = draw_frontier(axs[j][i], final_results, staircase=False)
            axs[j][i].errorbar(
                x=x,
                y=y,
                xerr=xerr,
                yerr=yerr,
                fmt="none",
                ecolor="black",
                alpha=0.5,
                capsize=2,
                linewidth=1.0,
                zorder=0,
            )
        axs[j][i].set_title(f"{model_names[j]}, {setting_names[i]}", fontsize=16)
        axs[j][i].set_xlabel("Energy (Wh)")
        axs[j][i].set_ylabel(f"ImageNet-C Acc {rightarrow}")
        axs[j][i].grid(True, linestyle=":")

        axs[0, 1].set_xlabel("")
        axs[0, 0].set_xlabel("")
        axs[0, 1].set_ylabel("")
        axs[1, 1].set_ylabel("")

        groups = {}
        methods = {}
        group_labels = {
            "No Adaptation",
            "No Backpropagation",
            "Normalization Backpropagation",
            "Subset Backpropagation",
        }
        for ax in axs.flat:
            handles, labels = ax.get_legend_handles_labels()
            for h, l in zip(handles, labels):
                if l in group_labels:
                    groups.setdefault(l, h)
                else:
                    methods.setdefault(l, h)  # keep first handle seen for each label

        for leg in list(fig.legends):
            leg.remove()
        for ax in axs.flat:
            if ax.get_legend() is not None:
                ax.get_legend().remove()

        fig.legend(
            methods.values(),
            methods.keys(),
            title="Method",
            loc="center left",
            bbox_to_anchor=(1.01, 0.65),
        )
        fig.legend(
            groups.values(),
            groups.keys(),
            title="Group",
            loc="upper left",
            bbox_to_anchor=(1.01, 0.35),
        )
        for leg in list(fig.legends):
            leg._legend_box.align = "left"
plt.tight_layout(pad=1.5)
plt.savefig(f"{args.out}/fig3_resnet_vit.png", dpi=300, bbox_inches="tight")
print(f"Saved plot to {args.out}/")
