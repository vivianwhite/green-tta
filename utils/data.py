import glob
import os
import sys

import numpy as np
import torch
from imagecorruptions import corrupt as apply_corruption
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder


def get_corruption_dataloader(
    corrupt_name,
    transform,
    level,
    data_dir="/YOUR_PATH/datasets/imagenet-c",
    batch_size=64,
    num_workers=4,
):
    corrupt_path = os.path.join(data_dir, corrupt_name, str(level))

    dataset = datasets.ImageFolder(corrupt_path, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


def load_imagenet_train(n_examples, data_dir, seed=0):
    transforms_test = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
    )
    imagenet_train = ImageFolder(data_dir + "/train", transforms_test)
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        imagenet_train, batch_size=n_examples, shuffle=True, generator=g, num_workers=4
    )
    x_train, y_train = next(iter(loader))
    return x_train, y_train


def make_corrupted_trainset(
    corruption, severity, n_samples, train_dir, out_dir, seed=0
):
    save_dir = os.path.join(out_dir, corruption, f"severity{severity}")
    if len(glob.glob(os.path.join(save_dir, "*.png"))) == n_samples:
        print(f"[skip] {save_dir} already has {n_samples} images")
        return save_dir
    os.makedirs(save_dir, exist_ok=True)
    if not train_dir or not os.path.isdir(train_dir):
        sys.exit(
        "[error] ImageNet directory not found. Pass --imagenet /path/to/imagenet "
        "or set IMAGENET_DIR in .env."
    )
    x_train_clean, y_train_clean = load_imagenet_train(
        n_examples=n_samples, data_dir=train_dir, seed=seed
    )

    for i in range(n_samples):
        img = x_train_clean[i]
        label = y_train_clean[i].item()
        image_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        corrupted = apply_corruption(
            image_np, corruption_name=corruption, severity=severity
        )
        fname = f"{i:07d}_label{int(label)}.png"
        Image.fromarray(corrupted).save(os.path.join(save_dir, fname))
    print(f"Saved {n_samples} corrupted images to {save_dir}")


def load_corrupted_trainset(corruption, severity, n_samples, model, out_dir, seed=0):
    save_dir = os.path.join(out_dir, corruption, f"severity{severity}")

    if model in ["vit", "vit-s"]:
        norm = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    elif model in ["resnet50", "efficientnet", "mobilenet-conv", "mobilenet-hybrid"]:
        norm = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
    transform = transforms.Compose([transforms.ToTensor(), norm])
    files = sorted(os.listdir(save_dir))[:n_samples]
    x_ft, y_ft = [], []
    for fname in files:
        label = int(fname.split("_label")[1].split(".png")[0])
        img = Image.open(os.path.join(save_dir, fname)).convert("RGB")
        x_ft.append(transform(img))
        y_ft.append(label)
    x_ft = torch.stack(x_ft)
    y_ft = torch.tensor(y_ft, dtype=torch.long)
    return x_ft, y_ft


def load_corrupted_val(corruption, severity, n_samples, model, out_dir, seed=0):
    save_dir = os.path.join(out_dir, corruption, f"severity{severity}")

    if model in ["vit", "vit-s"]:
        norm = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    elif model in ["resnet50", "efficientnet", "mobilenet-conv", "mobilenet-hybrid"]:
        norm = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
    transform = transforms.Compose([transforms.ToTensor(), norm])
    files = sorted(os.listdir(save_dir))[5000 : 5000 + n_samples]
    x_ft, y_ft = [], []
    for fname in files:
        label = int(fname.split("_label")[1].split(".png")[0])
        img = Image.open(os.path.join(save_dir, fname)).convert("RGB")
        x_ft.append(transform(img))
        y_ft.append(label)
    x_ft = torch.stack(x_ft)
    y_ft = torch.tensor(y_ft, dtype=torch.long)
    return x_ft, y_ft


def generate_corrupted_trainsets(
    corruptions, severity, max_ft_percent, train_dir, out_dir, seed=0
):
    n_samples = max(1, int(max_ft_percent * 50000)) + 5000  # e.g. 10% -> 500
    print(f"Generating {n_samples} samples")
    for corrupt in corruptions:
        make_corrupted_trainset(
            corruption=corrupt,
            severity=severity,
            n_samples=n_samples,
            train_dir=train_dir,
            out_dir=out_dir,
            seed=seed,
        )
