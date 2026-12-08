import argparse
import matplotlib.pyplot as plt
import pandas as pd
import os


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

args = parse_args()
os.makedirs(args.out, exist_ok=True)
if args.reference:
    args.results_dir="reference_results"

rightarrow = "\u2192"
plt.rcParams.update({"font.size": 16})
plt.rcParams.update({"axes.titlesize": 18})
plt.rcParams["font.family"] = "serif"
uparrow = "\u2191"


models = [
    "resnet50",
    "vit",
    "vit-s",
    "efficientnet",
    "mobilenet-conv",
    "mobilenet-hybrid",
]

model_info = {
    "resnet50": ["ResNet-50", "C0", "ltta"],
    "vit": ["ViT-B", "C1", "eata"],
    "vit-s": ["ViT-S", "C2", "eata"],
    "efficientnet": ["EfficientNet", "C3", "tent"],
    "mobilenet-conv": ["MobileNet-C", "C4", "tent"],
    "mobilenet-hybrid": ["MobileNet-H", "C5", "tent"],
}

fig, axes = plt.subplots(figsize=(9, 5))
for i, setting in enumerate(["episodic"]):
    data = pd.read_csv(f"{args.results_dir}/benchmark/{setting}_agg_log.csv")
    for model in models:
        data_model = data[data["model"] == model]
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
        final_results["kwh_mean"] = final_results["kwh_mean"] * 1000
        final_results["kwh_std"] = final_results["kwh_std"] * 1000

        baseline_acc_mean = final_results[final_results["method"] == "baseline"][
            "acc_mean"
        ].values[0]
        baseline_kwh_mean = final_results[final_results["method"] == "baseline"][
            "kwh_mean"
        ].values[0]
        baseline_acc_std = final_results[final_results["method"] == "baseline"][
            "acc_std"
        ].values[0]
        baseline_kwh_std = final_results[final_results["method"] == "baseline"][
            "kwh_std"
        ].values[0]
        info = model_info[model]
        label = info[0]
        color = info[1]
        method = info[2]

        method_acc_mean = final_results[final_results["method"] == method][
            "acc_mean"
        ].values[0]
        method_kwh_mean = final_results[final_results["method"] == method][
            "kwh_mean"
        ].values[0]
        method_acc_std = final_results[final_results["method"] == method][
            "acc_std"
        ].values[0]
        method_kwh_std = final_results[final_results["method"] == method][
            "kwh_std"
        ].values[0]

        if i == 0 and model == "resnet50":  # only plot the TTA/inference labels once
            plt.scatter(
                method_kwh_mean,
                method_acc_mean,
                s=150,
                color="black",
                marker="D",
                edgecolor="k",
                linewidth=0.5,
                zorder=0,
                label="TTA",
            )
            plt.scatter(
                baseline_kwh_mean,
                baseline_acc_mean,
                s=150,
                color="black",
                marker="s",
                edgecolor="k",
                linewidth=0.5,
                zorder=0,
                label="Inference",
            )

        axes.scatter(
            baseline_kwh_mean,
            baseline_acc_mean,
            s=150,
            color=color,
            marker="s",
            edgecolor="k",
            linewidth=0.5,
        )

        plt.scatter(
            method_kwh_mean,
            method_acc_mean,
            s=150,
            color=color,
            marker="o",
            linewidth=0.5,
            label=label,
            zorder=0,
        )

        axes.scatter(
            method_kwh_mean,
            method_acc_mean,
            s=150,
            color=color,
            marker="D",
            edgecolor="k",
            linewidth=0.5,
        )  # ,label=label)
        axes.errorbar(
            x=method_kwh_mean,
            y=method_acc_mean,
            xerr=method_kwh_std,
            yerr=method_acc_std,
            fmt="none",
            ecolor="black",
            alpha=0.5,
            capsize=2,
            linewidth=1.0,
            zorder=0,
        )
        axes.plot(
            [baseline_kwh_mean, method_kwh_mean],
            [baseline_acc_mean, method_acc_mean],
            color=color,
            linestyle="--",
            alpha=0.7,
            zorder=1,  # Puts lines behind the scatter points
        )


plt.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
plt.title("Energy-Accuracy Tradeoff (episodic)")
plt.xlabel("Energy (Wh)")

plt.ylabel(f"ImageNet-C Acc {rightarrow}")
axes.set_xscale("log")
axes.set_xticks([1, 5, 10, 15])
import matplotlib

axes.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
plt.tight_layout()
plt.savefig(f"{args.out}/fig4_archs.png", dpi=300)
print(f"Saved plot to {args.out}/")
