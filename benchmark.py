import argparse
import copy
import csv
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from codecarbon import EmissionsTracker
from dotenv import load_dotenv
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from tqdm import tqdm

from utils.data import (
    generate_corrupted_trainsets,
    get_corruption_dataloader,
    load_corrupted_trainset,
    load_corrupted_val,
)
from utils.misc import gpu_warmup, load_base_model, set_seeds
from utils.tta import get_lr, setup_tta


def parse_args():
    parser = argparse.ArgumentParser(description="Adapt to ImageNet-C")
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for adapting"
    )
    parser.add_argument(
        "--level",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=5,
        help="severity level of imagenet-c corruptions",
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
        "--seed", type=int, default=0, help="random seed for reproducibility"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=[
            "resnet50",
            "vit",
            "efficientnet",
            "mobilenet-conv",
            "mobilenet-hybrid",
            "vit-s",
        ],
        help="model type",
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
        "--ft_percent",
        type=float,
        default=0.1,
        help="fraction of data to use for finetuning",
    )
    parser.add_argument(
        "--ft_epochs", type=int, default=10, help="num epochs to finetune for"
    )
    parser.add_argument(
        "--use_electricitymaps",
        action="store_true",
        help="whether to use electricitymaps for carbon intensity or regional avgs",
    )
    parser.add_argument(
        "--imagenet_c", type=str, default=os.getenv("IMAGENET_C_DIR"), help="path to imagenet_c directory"
    )
    parser.add_argument(
        "--imagenet",
        type=str,
        default=os.getenv("IMAGENET_DIR"),
        help="path to imagenet directory - required for EATA, FOA, and generating corrupted train set for oracles",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="whether to overwrite a saved seed"
    )
    parser.add_argument(
        "--corrupt_train_dir",
        type=str,
        default="corrupt-train",
        help="where to save/load the corrupted ImageNet training subsets for oracle",
    )
    return parser.parse_args()


def main():
    load_dotenv(".env")
    args = parse_args()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        sys.exit("[error] CUDA GPU not found. This version of the benchmark requires a GPU")
    set_seeds(args.seed)
    emissions_dir = "./emissions"
    os.makedirs(emissions_dir, exist_ok=True)
    api_key = os.getenv("CODECARBON_API_KEY")
    experiment_id = os.getenv("CODECARBON_EXPERIMENT_ID")
    if args.use_electricitymaps:
        electricitymaps_api_token = os.getenv("ELECTRICITYMAPS_API_KEY")
        if not electricitymaps_api_token:
            sys.exit("[error] --use_electricitymaps needs ELECTRICITYMAPS_API_KEY set in .env.")
    else:
        electricitymaps_api_token = None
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
    save_to_api = all([api_key, experiment_id])
    if bool(api_key) != bool(experiment_id):
        print("[warning] set both CODECARBON_API_KEY and CODECARBON_EXPERIMENT_ID in .env to upload. ")
    r_dir = "./results/benchmark/"
    os.makedirs(r_dir, exist_ok=True)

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
        generate_corrupted_trainsets(
            corruptions, args.level, 0.1, args.imagenet, args.corrupt_train_dir
        )
    else:
        method_name = args.method
    fmt_str = f"{args.setting}_{args.model}_{method_name}_{args.seed}"
    results = f"{r_dir}/{fmt_str}.csv"
    partial = results + ".partial"
    agg_results = f"{r_dir}/{args.setting}_agg_log.csv"

    # if result exists, skip, or use --overwrite
    if os.path.isfile(results):
        if not args.overwrite:
            print(
                f"[warning] {results} already exists, skipping. Use --overwrite to rerun."
            )
            sys.exit(0)
        print(f"[overwrite] rerunning {results}")
        if os.path.isfile(agg_results):
            agg = pd.read_csv(agg_results, dtype=str)
            keep = ~(
                (agg["model"] == args.model)
                & (agg["method"] == method_name)
                & (agg["seed"] == str(args.seed))
            )
            agg[keep].to_csv(agg_results, index=False, lineterminator="\n")

    # create headers if files are new
    if os.path.isfile(partial):
        print(f"[info] removing incomplete results from earlier failed run: {partial}")
        os.remove(partial)
    with open(partial, "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow(
                ["corruption", "severity", "accuracy", "kwh", "kgco2eq", "seconds"]
            )
    if not os.path.isfile(agg_results):
        with open(agg_results, "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow(
                [
                    "model",
                    "method",
                    "bs",
                    "lr",
                    "avg acc",
                    "avg kwh",
                    "avg kg",
                    "avg time",
                    "seed",
                ]
            )

    base_model, cfg = load_base_model(args.model, device)
    transform = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ]
    )

    if args.setting == "continual":
        gpu_warmup(base_model, device, n_batches=10, batch_size=64)
        adapt_model, _adapt_opt = setup_tta(args, method_name, base_model, device)

    acc_list = []
    time_list = []
    kwh_list = []
    kg_list = []
    for corrupt in corruptions:
        if args.setting == "episodic":
            gpu_warmup(base_model, device, n_batches=10, batch_size=64)
            adapt_model, _adapt_opt = setup_tta(args, method_name, base_model, device)

        tracker = EmissionsTracker(
            project_name=f"{method_name}_{args.model}_{args.setting}_{corrupt}_seed{args.seed}",
            output_dir=emissions_dir,
            save_to_api=save_to_api,
            api_key=api_key,
            experiment_id=experiment_id,
            electricitymaps_api_token=electricitymaps_api_token,
            tracking_mode="process",
            measure_power_secs=5,
            log_level="ERROR",
        )

        tracker.start()
        start = time.time()
        print(f"--- {corrupt},{args.setting},{args.method} ---")
        
        loader = get_corruption_dataloader(
            corrupt_name=corrupt,
            transform=transform,
            level=args.level,
            data_dir=args.imagenet_c,
            batch_size=args.batch_size,
            num_workers=4,
        )

        correct, total = 0, 0
        if args.method == "baseline":
            adapt_model.eval()
            for inputs, labels in tqdm(loader, desc=f"{corrupt}"):
                inputs = inputs.to(device)
                labels = labels.to(device)
                with torch.no_grad():
                    outputs = adapt_model(inputs)
                    preds = outputs.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
        elif args.method in ["tent", "eata", "sar", "foa", "eta", "bn", "lame", "ltta"]:
            for inputs, labels in tqdm(loader, desc=f"{corrupt}"):
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = adapt_model(inputs)
                with torch.no_grad():
                    preds = outputs.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
        elif args.method == "oracle":
            lr = get_lr(args.model, args.method, args.level, args.lr)
            n_ft = max(1, int(args.ft_percent * 50000))
            x_ft, y_ft = load_corrupted_trainset(
                corruption=corrupt,
                severity=args.level,
                n_samples=n_ft,
                model=args.model,
                out_dir=args.corrupt_train_dir,
            )
            ft_set = TensorDataset(x_ft, y_ft)

            adapt_model.train()
            adapt_model.requires_grad_(True)
            params = [p for p in adapt_model.parameters() if p.requires_grad]
            print("Len params: ", len(params))
            opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
            ft_bs = min(args.batch_size, n_ft)
            ft_loader = DataLoader(
                ft_set, batch_size=ft_bs, shuffle=True, drop_last=False
            )
            x_val, y_val = load_corrupted_val(
                n_samples=5000,
                severity=args.level,
                model=args.model,
                out_dir=args.corrupt_train_dir,
                corruption=corrupt,
            )
            val_set = TensorDataset(x_val, y_val)
            val_loader = DataLoader(
                val_set, args.batch_size, shuffle=False, drop_last=False
            )

            best_val_acc = -1
            best_state = None
            for epoch in range(args.ft_epochs):
                adapt_model.train()
                epoch_correct, epoch_total, epoch_loss = 0, 0, 0.0
                for x, y in ft_loader:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    out = adapt_model(x)
                    loss = torch.nn.functional.cross_entropy(out, y)
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        preds = out.argmax(dim=1)
                        epoch_correct += (preds == y).sum().item()
                        epoch_total += y.size(0)
                        epoch_loss += loss.item() * y.size(0)
                train_acc = epoch_correct / epoch_total
                train_loss = epoch_loss / epoch_total
                adapt_model.eval()
                val_correct, val_total = 0, 0
                with torch.no_grad():
                    for x, y in val_loader:
                        x, y = x.to(device), y.to(device)
                        preds = adapt_model(x).argmax(dim=1)
                        val_correct += (preds == y).sum().item()
                        val_total += y.size(0)
                val_acc = val_correct / val_total
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = copy.deepcopy(adapt_model.state_dict())
                print(
                    f"[{corrupt}] epoch {epoch}: "
                    f"train_acc={train_acc:.4f} train_loss={train_loss:.4f} "
                    f"val_acc={val_acc:.4f}"
                )
            adapt_model.load_state_dict(best_state)
            adapt_model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    preds = adapt_model(x).argmax(dim=-1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)

        acc = correct / total

        print(f"Accuracy on {corrupt}: {acc:.4f}")
        torch.cuda.synchronize()
        emissions_kg = tracker.stop()
        final_emissions = tracker.final_emissions_data
        energy_kwh = final_emissions.energy_consumed
        print("Energy (kwh): ", energy_kwh)
        print("Emissions (kg): ", emissions_kg)
        end = time.time()
        total = end - start
        with open(partial, mode="a", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [corrupt, args.level, f"{acc:.4f}", energy_kwh, emissions_kg, total]
            )
            f.flush()

        acc_list.append(acc)
        time_list.append(total)
        kwh_list.append(energy_kwh)
        kg_list.append(emissions_kg)

    avg_acc = np.mean(acc_list)
    avg_time = np.mean(time_list)
    avg_kwh = np.mean(kwh_list)
    avg_kg = np.mean(kg_list)
    lr = get_lr(args.model, args.method, args.level, args.lr)
    print(
        f"Average acc: {avg_acc:.4f}, average kwh: {avg_kwh:.6f}, avg kg: {avg_kg:.6f}"
    )
    with open(agg_results, mode="a", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                args.model,
                method_name,
                args.batch_size,
                lr,
                f"{avg_acc:.4f}",
                f"{avg_kwh:.6f}",
                f"{avg_kg:.6f}",
                f"{avg_time:.4f}",
                args.seed,
            ]
        )
    os.replace(partial, results)


if __name__ == "__main__":
    main()
