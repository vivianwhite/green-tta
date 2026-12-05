import random

import numpy as np
import timm
import torch


def set_seeds(seed):
    print("Seed: ", seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def gpu_warmup(model, device, n_batches=10, batch_size=64):
    print("Warming up GPU...")
    dummy = torch.randn(batch_size, 3, 224, 224).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(n_batches):
            _ = model(dummy)
    torch.cuda.synchronize()
    print("GPU warmup complete.")


def load_base_model(name, device):
    if name == "resnet50":
        model = timm.create_model("resnet50.a1_in1k", pretrained=True)
    elif name == "vit":
        model = timm.create_model("vit_base_patch16_224", pretrained=True)
    elif name == "vit-s":
        model = timm.create_model("vit_small_patch16_224", pretrained=True)
    elif name == "efficientnet":
        model = timm.create_model("efficientnet_b0", pretrained=True)
    elif name == "mobilenet-conv":
        model = timm.create_model(
            "mobilenetv4_conv_medium.e500_r224_in1k", pretrained=True
        )
    elif name == "mobilenet-hybrid":
        model = timm.create_model(
            "mobilenetv4_hybrid_medium.e500_r224_in1k", pretrained=True
        )
    cfg = model.default_cfg
    return model.to(device), cfg
