import argparse
import copy
import csv
import math
import os
import time
import types

import numpy as np
import timm
import torch
from robustbench.data import load_imagenet
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from tqdm import tqdm
from zeus.monitor import ZeusMonitor
from dotenv import load_dotenv

from methods import (
    FOA,
    SAM,
    PromptViT,
    eata,
    sar,
    tent,
)
from methods.sar.tent import softmax_entropy
from utils.data import (
    get_corruption_dataloader,
    load_corrupted_trainset,
    load_corrupted_val,
)
from utils.misc import gpu_warmup, load_base_model, set_seeds
from utils.tta import get_lr
from utils.zeus import (
    foa_forward_zeus,
    forward_and_adapt_eata_zeus,
    forward_and_adapt_sar_zeus,
    run_lame_adaptation_zeus,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Zeus TTA")
    parser.add_argument(
        "--method",
        choices=[
            "baseline",
            "tent",
            "eata",
            "sar",
            "lame",
            "foa",
            "oracle",
            "eta",
            "ltta",
            "bn",
        ],
        default="tent",
        help="which tta method to use",
    )
    parser.add_argument("--seed", type=int, help="random seed", default=0)
    parser.add_argument(
        "--model",
        type=str,
        help="architeture",
        choices=[
            "resnet50",
            "vit",
            "efficientnet",
            "mobilenet-conv",
            "mobilenet-hybrid",
            "vit-s",
        ],
        default="vit",
    )
    parser.add_argument("--ft_percent", type=float, help="amt of data to finetune on")
    parser.add_argument(
        "--imagenet_c", 
        type=str, 
        default=os.getenv("IMAGENET_C_DIR"),
        help="path to imagenet_c directory"
    )
    parser.add_argument(
        "--imagenet",
        type=str,
        default=os.getenv("IMAGENET_DIR"),
        help="path to imagenet directory",
    )
    return parser.parse_args()


def main():
    load_dotenv(".env")
    args = parse_args()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        sys.exit("[error] CUDA GPU not found. This version of the benchmark requires a GPU")
    set_seeds(args.seed)
    log_dir = "gaussian_noise_lvl_5.csv"
    r_dir = "./results/zeus"
    results = f"{r_dir}/{log_dir}"
    exists = os.path.isfile(results)
    os.makedirs(r_dir, exist_ok=True)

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

    if args.method == "oracle":
        method_name = f"oracle_{args.ft_percent}"
    else:
        method_name = args.method
    with open(results, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(
                [
                    "model",
                    "method",
                    "setup",
                    "forward",
                    "backward",
                    "optimizer",
                    "method_specific",
                    "seed",
                    "acc",
                    "time",
                ]
            )

    monitor = ZeusMonitor(gpu_indices=[0], approx_instant_energy=False)
    base_model, cfg = load_base_model(args.model, device)
    transform = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ]
    )

    loader = get_corruption_dataloader(
        corrupt_name="gaussian_noise",
        transform=transform,
        level=5,
        data_dir=args.imagenet_c,
        batch_size=64,
        num_workers=4,
    )
    component_energy = {
        "setup": [],
        "forward": [],
        "backward": [],
        "optimizer": [],
        "method_specific": [],
    }
    correct, total = 0, 0
    start = time.time()
    total_j = 0
    if args.method == "baseline":
        gpu_warmup(base_model, device, n_batches=10, batch_size=64)
        base_model.eval()
        component_energy["setup"].append(0)
        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            monitor.begin_window("forward")
            outputs = base_model(inputs)
            torch.cuda.synchronize()
            forward_m = monitor.end_window("forward")
            component_energy["forward"].append(forward_m.total_energy)
            component_energy["backward"].append(0)
            component_energy["optimizer"].append(0)
            component_energy["method_specific"].append(0)
            total_j += forward_m.total_energy
            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total
        print(f"Accuracy: {acc:.4f}")
    elif args.method == "tent":
        model = tent.configure_model(base_model)
        params, param_names = tent.collect_params(model)
        print(f"Adapting {len(params)} params")
        lr = get_lr(args.model, args.method, 5, None)
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        adapt_model = tent.Tent(model, optimizer)
        gpu_warmup(adapt_model, device, n_batches=10, batch_size=64)

        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            monitor.begin_window("forward")
            outputs = adapt_model.model(inputs)
            torch.cuda.synchronize()
            forward_m = monitor.end_window("forward")

            monitor.begin_window("backward")
            loss = softmax_entropy(outputs).mean()
            loss.backward()
            torch.cuda.synchronize()
            backward_m = monitor.end_window("backward")

            monitor.begin_window("optimizer")
            adapt_model.optimizer.step()
            adapt_model.optimizer.zero_grad()
            torch.cuda.synchronize()
            optimizer_m = monitor.end_window("optimizer")

            component_energy["setup"].append(0)
            component_energy["forward"].append(forward_m.total_energy)
            component_energy["backward"].append(backward_m.total_energy)
            component_energy["optimizer"].append(optimizer_m.total_energy)
            component_energy["method_specific"].append(0)

            total_j += forward_m.total_energy
            total_j += backward_m.total_energy
            total_j += optimizer_m.total_energy
            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total
        print(f"Accuracy: {acc:.4f}")
        print("Total J: ", total_j)
    elif args.method == "bn":
        model = tent.configure_model(base_model)
        params, param_names = tent.collect_params(model)
        print(f"Adapting {len(params)} params")
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        adapt_model = tent.Tent(model, optimizer)
        gpu_warmup(adapt_model, device, n_batches=10, batch_size=64)

        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            monitor.begin_window("forward")
            outputs = adapt_model.model(inputs)
            torch.cuda.synchronize()
            forward_m = monitor.end_window("forward")

            component_energy["setup"].append(0)
            component_energy["forward"].append(forward_m.total_energy)
            component_energy["backward"].append(0)
            component_energy["optimizer"].append(0)
            component_energy["method_specific"].append(0)

            total_j += forward_m.total_energy
            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total
        print(f"Accuracy: {acc:.4f}")
        print("Total J: ", total_j)
    elif args.method == "eta":
        model = eata.configure_model(base_model)
        params, param_names = eata.collect_params(model)
        lr = get_lr(args.model, args.method, 5, None)
        print(f"Adapting {len(params)} params")
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        adapt_model = eata.EATA(
            model, optimizer, e_margin=math.log(1000) * 0.40, d_margin=0.05
        )
        gpu_warmup(adapt_model, device, n_batches=10, batch_size=64)
        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs, n_reliable, n_filtered, updated_probs, energy = (
                forward_and_adapt_eata_zeus(
                    inputs,
                    adapt_model.model,
                    adapt_model.optimizer,
                    adapt_model.e_margin,
                    monitor,
                )
            )

            for k, v in energy.items():
                component_energy[k].append(v)
            component_energy["setup"].append(0)

            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total
        print(f"Accuracy: {acc:.4f}")
    elif args.method == "eata":
        model = eata.configure_model(base_model)
        params, param_names = eata.collect_params(model)
        lr = get_lr(args.model, args.method, 5, None)
        x_clean, y_clean = load_imagenet(
            n_examples=2000,
            data_dir=args.imagenet,
        )
        fisher_dataset = TensorDataset(x_clean, y_clean)
        fisher_loader = DataLoader(fisher_dataset, batch_size=64, shuffle=False)
        print(f"Adapting {len(params)} params")
        ewc_optimizer = torch.optim.SGD(params, 0.001)
        fishers = {}
        train_loss_fn = nn.CrossEntropyLoss().to(device)

        monitor.begin_window("setup")
        for iter_, (images, targets) in enumerate(fisher_loader, start=1):
            images = images.cuda(non_blocking=True)
            outputs = model(images)
            _, targets = outputs.max(1)
            loss = train_loss_fn(outputs, targets)
            loss.backward()
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if iter_ > 1:
                        fisher = (
                            param.grad.data.clone().detach() ** 2 + fishers[name][0]
                        )
                    else:
                        fisher = param.grad.data.clone().detach() ** 2
                    if iter_ == len(fisher_loader):
                        fisher = fisher / iter_
                    p = param.data.clone().detach()
                    fishers.update({name: [fisher, p]})
            ewc_optimizer.zero_grad()
        del ewc_optimizer
        torch.cuda.synchronize()
        setup_m = monitor.end_window("setup")

        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        adapt_model = eata.EATA(
            model,
            optimizer,
            fishers,
            fisher_alpha=2000.0,
            e_margin=math.log(1000) * 0.40,
            d_margin=0.05,
        )
        gpu_warmup(adapt_model, device, n_batches=10, batch_size=64)
        current_model_probs = None
        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs, n_reliable, n_filtered, updated_probs, energy = (
                forward_and_adapt_eata_zeus(
                    inputs,
                    adapt_model.model,
                    adapt_model.optimizer,
                    adapt_model.e_margin,
                    monitor,
                    fishers=adapt_model.fishers,
                    current_model_probs=current_model_probs,
                )
            )
            current_model_probs = updated_probs

            for k, v in energy.items():
                component_energy[k].append(v)

            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        component_energy["setup"].append(setup_m.total_energy)
        acc = correct / total
        print(f"Accuracy: {acc:.4f}")

    elif args.method == "sar":
        model = sar.configure_model(base_model)
        params, param_names = sar.collect_params(model)
        lr = get_lr(args.model, args.method, 5, None)
        print(f"Adapting {len(params)} params")
        base_optimizer = torch.optim.SGD
        optimizer = SAM(params, base_optimizer, lr=lr, momentum=0.9)
        adapt_model = sar.SAR(model, optimizer, margin_e0=math.log(1000) * 0.40)
        gpu_warmup(adapt_model, device, n_batches=10, batch_size=64)
        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs, ema, reset_flag, energy = forward_and_adapt_sar_zeus(
                inputs,
                adapt_model.model,
                adapt_model.optimizer,
                monitor,
                adapt_model.margin_e0,
            )

            for k, v in energy.items():
                component_energy[k].append(v)
            component_energy["setup"].append(0)
            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total
        print(f"Accuracy: {acc:.4f}")
    elif args.method == "foa":
        base_model.eval()
        base_model.requires_grad_(False)
        model = PromptViT(base_model, 3).to(device)
        adapt_model = FOA(model=model, fitness_lambda=0.4, popsize=2)

        transform_clean = transforms.Compose(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        clean_dataset = datasets.ImageFolder(
            root=f"{args.imagenet}/val", transform=transform_clean
        )

        indices = list(range(200))
        clean_subset = torch.utils.data.Subset(clean_dataset, indices)

        foa_loader = DataLoader(
            clean_subset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True
        )
        monitor.begin_window("setup")
        adapt_model.obtain_origin_stat(foa_loader)
        torch.cuda.synchronize()
        setup_m = monitor.end_window("setup")

        gpu_warmup(adapt_model, device, n_batches=10, batch_size=64)
        adapt_model.forward = types.MethodType(foa_forward_zeus, adapt_model)
        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs, energy = adapt_model(inputs, monitor)
            for k, v in energy.items():
                component_energy[k].append(v)
            component_energy["backward"].append(0)
            component_energy["optimizer"].append(0)

            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        component_energy["setup"].append(setup_m.total_energy)
        acc = correct / total
        print(f"Accuracy: {acc:.4f}")

    elif args.method == "ltta":
        kernel_size = 3
        level = 2
        adapt_model = timm.create_model(
            "resnet50_dwt_se",
            dwt_kernel_size=[kernel_size, kernel_size, kernel_size],
            dwt_level=[level, level, level],
            dwt_bn=[1, 321, 0],
            pretrained=False,
        ).to(device)
        lr = get_lr(args.model, args.method, 5, None)
        adapt_opt = torch.optim.SGD(
            [p for n, p in adapt_model.named_parameters() if "dwt" in n],
            lr=lr,
            momentum=0.9,
        )
        ### TODO: add command to install warmup ckpt automatically
        warmup_ckpt = ".ckpts/ResNet50/L_TTA.pth.tar"
        ckpt = torch.load(warmup_ckpt, map_location=device, weights_only=False)
        sd = ckpt["state_dict"]
        adapt_model.load_state_dict(sd, strict=False)
        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            adapt_opt.zero_grad()
            adapt_model.train()
            monitor.begin_window("forward")
            outputs = adapt_model(inputs, is_test=True)
            torch.cuda.synchronize()
            forward_m = monitor.end_window("forward")

            monitor.begin_window("backward")
            nll_loss = adapt_model.get_nll_loss()
            loss = nll_loss.mean()
            loss.backward()
            torch.cuda.synchronize()
            backward_m = monitor.end_window("backward")

            monitor.begin_window("optimizer")
            adapt_opt.step()
            torch.cuda.synchronize()
            opt_m = monitor.end_window("optimizer")
            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            component_energy["setup"].append(0)
            component_energy["method_specific"].append(0)
            component_energy["forward"].append(forward_m.total_energy)
            component_energy["backward"].append(backward_m.total_energy)
            component_energy["optimizer"].append(opt_m.total_energy)
            total_j += forward_m.total_energy
            total_j += backward_m.total_energy
            total_j += opt_m.total_energy
        print("Total J: ", total_j)

    elif args.method == "lame":
        for inputs, labels in tqdm(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs, energy = run_lame_adaptation_zeus(
                model=base_model,
                inputs=inputs,
                monitor=monitor,
                knn=5,
                bound_lambda=1.0,
            )
            for k, v in energy.items():
                component_energy[k].append(v)
            component_energy["backward"].append(0)
            component_energy["optimizer"].append(0)
            component_energy["setup"].append(0)
            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

    elif args.method == "oracle":
        adapt_model = base_model
        lr = get_lr(args.model, args.method, 5, None)
        n_ft = max(1, int(args.ft_percent * 50000))
        x_ft, y_ft = load_corrupted_trainset(
            corruption="gaussian_noise",
            severity=5,
            n_samples=n_ft,
            model=args.model,
            seed=args.seed,
            out_dir="corrupt-train/",
        )
        ft_set = TensorDataset(x_ft, y_ft)

        adapt_model.train()
        adapt_model.requires_grad_(True)
        params = [p for p in adapt_model.parameters() if p.requires_grad]
        print("Len params: ", len(params))
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
        ft_bs = min(64, n_ft)
        ft_loader = DataLoader(ft_set, batch_size=ft_bs, shuffle=True, drop_last=False)
        x_val, y_val = load_corrupted_val(
            n_samples=5000,
            severity=5,
            model=args.model,
            out_dir="corrupt-train",
            corruption="gaussian_noise",
        )
        val_set = TensorDataset(x_val, y_val)
        val_loader = DataLoader(val_set, 64, shuffle=False, drop_last=False)
        monitor.begin_window("setup")
        best_val_acc = -1
        best_state = None
        for epoch in range(10):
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
                f"epoch {epoch}: "
                f"train_acc={train_acc:.4f} train_loss={train_loss:.4f} "
                f"val_acc={val_acc:.4f}"
            )
        adapt_model.load_state_dict(best_state)
        torch.cuda.synchronize()
        setup_m = monitor.end_window("setup")

        adapt_model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in tqdm(loader):
                x, y = x.to(device), y.to(device)
                monitor.begin_window("forward")
                preds = adapt_model(x).argmax(dim=-1)
                torch.cuda.synchronize()
                forward_m = monitor.end_window("forward")
                correct += (preds == y).sum().item()
                total += y.size(0)
                component_energy["setup"].append(setup_m.total_energy)
                component_energy["method_specific"].append(0)
                component_energy["forward"].append(forward_m.total_energy)
                component_energy["backward"].append(0)
                component_energy["optimizer"].append(0)
    acc = correct / total
    end = time.time()
    total = end - start
    result_logs = {k: np.mean(v) for k, v in component_energy.items()}

    with open(results, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                args.model,
                method_name,
                f"{result_logs['setup']:.4f}",
                f"{result_logs['forward']:.4f}",
                f"{result_logs['backward']:.4f}",
                f"{result_logs['optimizer']:.4f}",
                f"{result_logs['method_specific']:.4f}",
                args.seed,
                f"{acc:.4f}",
                f"{total:.2f}",
            ]
        )


if __name__ == "__main__":
    main()
