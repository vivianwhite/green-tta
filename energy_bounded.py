### Note: Several fuunctions in this script were generated with Claude Sonnet 5.5.

import argparse
import csv
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from tqdm import tqdm
from dotenv import load_dotenv

from utils.data import get_corruption_dataloader
from utils.misc import load_base_model, set_seeds
from utils.tta import setup_tta


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=[
            "resnet50",
            "vit",
            "vit-s",
            "efficientnet",
            "mobilenet-conv",
            "mobilenet-hybrid",
        ],
        help="model type",
    )
    parser.add_argument(
        "--method",
        choices=[
            "baseline",
            "tent",
            "eata",
            "sar",
            "lame",
            "ltta",
            "foa",
            "oracle",
            "eta",
            "bn",
        ],
        default="tent",
        help="which tta method to use",
    )
    parser.add_argument(
        "--level", type=int, default=5, help="imagenet-c corruption severity level"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-5, help="learning rate for optimizer"
    )
    parser.add_argument(
        "--setting",
        type=str,
        default="episodic",
        choices=["episodic", "continual"],
        help="continual/online or episodic adaptation",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="random seed for reproducibility"
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=2.0,
        help="budget as a multiple of plain-inference energy (>= 1)",
    )
    parser.add_argument(
        "--ft_percent", type=float, default=0.1, help="% of data to use for finetuning"
    )
    parser.add_argument(
        "--zeus_csv",
        default="results/zeus/gaussian_noise_lvl_5.csv",
        help="seed-averaged Zeus costs: model,method,setup,forward,"
        "backward,optimizer,method_specific",
    )
    parser.add_argument("--reference", action="store_true",
        help="use the published results in reference_results/")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--imagenet_c",
        type=str,
        default=os.getenv("IMAGENET_C_DIR"),
        help="path to imagenet-c directory",
    )
    parser.add_argument(
        "--imagenet",
        type=str,
        default=os.getenv("IMAGENET_DIR"),
        help="path to imagenet directory",
    )
    return parser.parse_args()


def load_cost(zeus_csv, seed, model, method):
    df = pd.read_csv(zeus_csv)
    required = df[(df["model"] == model) & (df["method"] == method)]
    if required.empty:
        sys.exit(f"[error] {zeus_csv} is missing results needed for {model}, {method}\n"
                 "Run profile_zeus.py first, "
                 "or pass --zeus_csv reference_results/zeus/gaussian_noise_lvl_5.csv "
                 "to use the published results.")

    # df = df[df.seed != 0]
    df = df[df.model == model]
    cols = ["setup", "forward", "backward", "optimizer", "method_specific"]
    df = df.groupby(["method"])[cols].mean()
    e_base = df.loc["baseline", "forward"]
    costs = {
        m: (r.forward + r.backward + r.optimizer + r.method_specific, r.setup)
        for m, r in df.iterrows()
    }
    print(costs)
    return costs, e_base


def adaptation_period(e_adapt, e_base, budget, T, setup=0.0):
    spare = budget - setup - T * e_base
    if spare <= 0:
        return None
    extra = e_adapt - e_base
    if extra <= 0:
        return 1
    n_affordable = spare / extra
    return max(1, math.ceil(T / n_affordable))


def charged_energy(n_adapted, T, e_adapt, e_base, setup=0.0):
    return (
        (setup if n_adapted > 0 else 0.0)
        + n_adapted * e_adapt
        + (T - n_adapted) * e_base
    )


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


def should_adapt(t, rho):
    """Adapt iff t mod C == 0 for rho = 1/C (also works for non-integer 1/rho).
    t is the 0-indexed batch position."""
    return math.ceil((t + 1) * rho - 1e-9) > math.ceil(t * rho - 1e-9)


def delayed_eval_energy(model, data_loader, C, device, delay=0):
    """Same loop as Alfarra's delayed_eval_online function"""
    num_samples, num_correct, n_adapted = 0, 0, 0
    for images, labels in tqdm(data_loader):
        images, labels = images.to(device), labels.to(device)
        if delay == 0:
            output = model(images)
            n_adapted += 1
            delay = C - 1
        else:
            with torch.no_grad():
                if hasattr(model, "predict_no_adapt"):
                    output = model.predict_no_adapt(images)
                else:
                    output = model.model(images)
            delay -= 1
        num_correct += (output.argmax(1) == labels).sum().item()
        num_samples += images.shape[0]
    return num_correct, num_samples, n_adapted, delay


def main():
    load_dotenv(".env")
    args = parse_args()
    if args.reference:
        args.zeus_csv = "reference_results/zeus/gaussian_noise_lvl_5.csv"
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        sys.exit("[error] CUDA GPU not found. This version of the benchmark requires a GPU")
    set_seeds(args.seed)
    emissions_dir = "./emissions/bounded"
    os.makedirs(emissions_dir, exist_ok=True)
    api_key = os.getenv("CODECARBON_API_KEY")
    experiment_id = os.getenv("CODECARBON_EXPERIMENT_ID")
    save_to_api = all([api_key, experiment_id])
    if bool(api_key) != bool(experiment_id):
        print("[warning] set both CODECARBON_API_KEY and CODECARBON_EXPERIMENT_ID in .env to upload. ")

    if not args.imagenet_c or not os.path.isdir(args.imagenet_c):
        sys.exit(
            "[error]: ImageNet-C directory not found. Pass --imagenet_c /path/to/imagenet-c "
            " or set IMAGENET_C_DIR in .env"
        )
    needs_imagenet = args.method in ['eata', 'foa']
    if needs_imagenet and (not args.imagenet or not os.path.isdir(args.imagenet)):
        sys.exit(
            f"[error]: {args.method} needs clean ImageNet samples. Pass --imagenet /path/to/imagenet "
            "or set IMAGENET_DIR in .env"
        )
    r_dir = "results/energy_bounded.csv"
    os.makedirs(r_dir, exist_ok=True)

    if not os.path.isfile(args.zeus_csv):
        sys.exit(f"[error] results file not found: {args.zeus_csv}\n"
             "Run profile_zeus.py first, "
             "or pass --reference to use the published results.")

    corruptions = [
        "gaussian_noise",
        "shot_noise",
        "impulse_noise",
        "defocus_blur",
        "glass_blur",
        "motion_blur",
        "zoom_blur",
        "snow",
        "frost",
        "fog",
        "brightness",
        "contrast",
        "elastic_transform",
        "pixelate",
        "jpeg_compression",
    ]
    if args.method == "oracle":
        method_name = f"oracle_{args.ft_percent}"
    else:
        method_name = args.method

    costs, e_base = load_cost(args.zeus_csv, args.seed, args.model, method_name)
    e_adapt, setup = costs[method_name]

    base_model, cfg = load_base_model(args.model, device)
    transform = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ]
    )
    loaders = {
        c: get_corruption_dataloader(c, transform, 5, str(args.imagenet_c))
        for c in corruptions
    }
    T = sum(len(l) for l in loaders.values())  # total incoming batches
    budget = args.beta * T * e_base
    C = adaptation_period(e_adapt, e_base, budget, T, setup)
    if C is None:
        print("too expensive")
        return
    else:
        print("C: ", C)

    correct = total = n_adapted = n_batches = 0
    delay = 0
    if args.setting == "continual":
        adapt_model, _ = setup_tta(args, method_name, base_model, device)
    per_corrupt = {}
    for corrupt in corruptions:
        if args.setting == "episodic":
            adapt_model, _ = setup_tta(args, method_name, base_model, device)
        c, n, a, delay = delayed_eval_energy(
            adapt_model, loaders[corrupt], C, device, delay
        )
        correct, total, n_adapted = correct + c, total + n, n_adapted + a
        print(
            f"[{args.model} {method_name} seed={args.seed}] {corrupt:<20s} "
            f"acc={c / n:.4f}  running_mean={correct / total:.4f}  "
            f"adapted={a}",
            flush=True,
        )
        per_corrupt[corrupt] = c / n
    acc = correct / total
    energy = charged_energy(n_adapted, T, e_adapt, e_base, setup)
    charged = energy / (T * e_base)
    print(
        f"{args.model} {method_name} {args.setting} beta={args.beta} C={C} "
        f"acc={acc:.4f} adapted={n_adapted}/{T} "
        f"charged={charged:.2f}x baseline"
    )

    new = not os.path.exists(r_dir)
    with open(r_dir, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(
                [
                    "model",
                    "method",
                    "setting",
                    "seed",
                    "beta",
                    "C",
                    "acc",
                    "n_adapted",
                    "n_batches",
                    "charged_energy",
                ]
            )
        w.writerow(
            [
                args.model,
                method_name,
                args.setting,
                args.seed,
                args.beta,
                C,
                acc,
                n_adapted,
                T,
                f"{charged:.2f}",
            ]
        )


if __name__ == "__main__":
    main()
