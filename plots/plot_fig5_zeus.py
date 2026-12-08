import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brokenaxes import brokenaxes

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
        help="directory to save pots in",
    )
    parser.add_argument("--reference", action="store_true",
        help="use the published results in reference_results/")
    return parser.parse_args()

args = parse_args()
os.makedirs(args.out, exist_ok=True)
if args.reference:
    args.results_dir="reference_results"

plt.rcParams.update({"font.size": 16})
plt.rcParams.update({"axes.titlesize": 21})
plt.rcParams["font.family"] = "serif"

file = f"{args.results_dir}/zeus/gaussian_noise_lvl_5.csv"
data = pd.read_csv(file)
data = data.drop("acc", axis=1)
data = data[data.method != "oracle_0.1"]
data = data[data.method != "oracle_0.01"]
data = data[data.method != "come"]
model = "resnet50"
resnet_data = data[(data["seed"] != 0) & (data["model"] == model)].copy()
components = ["setup", "forward", "backward", "optimizer", "method_specific"]
resnet_data["total_energy"] = resnet_data[components].sum(axis=1)

labels = ["Setup", "Forward", "Backward", "Optimizer", "Method Specific"]
colors = ["C0", "C1", "C2", "C3", "C4"]

methods = {
    "baseline": "Inference",
    "lame": "LAME",
    "ltta": "L-TTA",
    "tent": "Tent",
    "eta": "ETA",
    "eata": "EATA",
    "sar": "SAR",
    "bn": "BN",
}

# Mean per method
means = resnet_data.groupby("method")[components + ["total_energy"]].mean()

# Reference: total energy of a standard inference forward pass
ref = means.loc["baseline", "total_energy"]
rel = means[components].div(ref)  # each component as a multiple of the reference
rel["total"] = rel.sum(axis=1)
rel = rel.sort_values("total")
rel["xlabel"] = rel.index.map(methods)

# Std of the total (relative), for error bars
std_total = resnet_data.groupby("method")["total_energy"].std().div(ref).loc[rel.index]

bottoms = np.zeros(len(rel))

fig = plt.figure(figsize=(12, 6))
bax = brokenaxes(
    ylims=((0, 8), (204, 216)),
    hspace=0.2,
    height_ratios=[1, 3],  # tweak to give the bottom segment more room
    despine=True,
    fig=fig,
)


for comp, label, color in zip(components, labels, colors):
    bax.bar(
        rel.xlabel,
        rel[comp],
        bottom=bottoms,
        label=label,
        color=color,
        edgecolor="black",
        alpha=0.85,
    )
    bottoms += rel[comp].values
bax.errorbar(
    rel.xlabel,
    rel["total"],
    yerr=std_total,
    fmt="none",
    ecolor="black",
    capsize=3,
    lw=1,
)
for i, tot in enumerate(rel["total"]):
    bax.text(
        i,
        tot + std_total.iloc[i] + 0.0025 * rel["total"].max(),
        f"{tot:.1f}×",
        ha="center",
        va="bottom",
        fontsize=20,
    )

bax.axhline(1.0, color="gray", ls="--", lw=1)  # 1x = standard inference
bax.set_ylabel("Energy relative to standard inference (×)", labelpad=40)
bax.tick_params(axis="x", labelrotation=45)

bax.axs[0].set_yticks([204, 216])
bax.axs[1].set_yticks([0, 2, 4, 6])

bax.set_title("ResNet50 Energy Breakdown", fontsize=20)
bax.legend(title="Component", bbox_to_anchor=(1.02, 1), loc="upper left")
fig.canvas.draw()
plt.savefig(f"{args.out}/fig5a_resnet_zeus.png", dpi=300, bbox_inches="tight")

model = "vit"
### VIT ###
vit_data = data[(data["seed"] != 0) & (data["model"] == model)].copy()
vit_data["total_energy"] = data[components].sum(axis=1)
methods = {
    "baseline": "Inference",
    "lame": "LAME",
    "tent": "Tent",
    "eta": "ETA",
    "eata": "EATA",
    "sar": "SAR",
    "foa": "FOA",
}


# Mean per method
means = vit_data.groupby("method")[components + ["total_energy"]].mean()

# Reference: total energy of a standard inference forward pass
ref = means.loc["baseline", "total_energy"]
rel = means[components].div(ref)  # each component as a multiple of the reference
rel["total"] = rel.sum(axis=1)
rel = rel.sort_values("total")
rel["xlabel"] = rel.index.map(methods)

std_total = vit_data.groupby("method")["total_energy"].std().div(ref).loc[rel.index]
bottoms = np.zeros(len(rel))

fig = plt.figure(figsize=(12, 6))
bax = brokenaxes(
    ylims=((0, 11), (84, 93)),
    hspace=0.2,
    height_ratios=[1, 3],  # tweak to give the bottom segment more room
    despine=True,
    fig=fig,
)


for comp, label, color in zip(components, labels, colors):
    bax.bar(
        rel.xlabel,
        rel[comp],
        bottom=bottoms,
        label=label,
        color=color,
        edgecolor="black",
        alpha=0.85,
    )
    bottoms += rel[comp].values
bax.errorbar(
    rel.xlabel,
    rel["total"],
    yerr=std_total,
    fmt="none",
    ecolor="black",
    capsize=3,
    lw=1,
)
for i, tot in enumerate(rel["total"]):
    bax.text(
        i,
        tot + std_total.iloc[i] + 0.0025 * rel["total"].max(),
        f"{tot:.1f}×",
        ha="center",
        va="bottom",
        fontsize=12,
    )

bax.axhline(1.0, color="gray", ls="--", lw=1)  # 1x = standard inference
bax.set_ylabel("Energy relative to standard inference (×)", labelpad=40)
bax.tick_params(axis="x", labelrotation=45)

bax.axs[1].set_yticks([0, 5, 10])
bax.set_title("ViT-B Energy Breakdown", fontsize=20)
bax.legend(title="Component", bbox_to_anchor=(1.02, 1), loc="upper left")
fig.canvas.draw()
plt.savefig(f"{args.out}/fig5b_vit_zeus.png", dpi=300, bbox_inches="tight")
print(f"Saved plots to {args.out}/")
