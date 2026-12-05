import copy
import math

import timm
import torch
from robustbench.data import load_imagenet
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from methods import (
    FOA,
    SAM,
    PromptViT,
    eata,
    run_lame_adaptation,
    sar,
    tent,
)


def get_lr(model, method_name, level, lr):
    LR_CONFIG = {
        "tent": {
            "resnet50": 0.00025 if level == 5 else 0.01,
            "vit": 0.001 if level == 5 else 0.01,
            "efficientnet": 0.01,
            "mobilenet-conv": 0.001,
            "mobilenet-hybrid": 0.001,
            "vit-s": 0.001,  # severity level 1 & 5
        },
        "eata": {
            "resnet50": 0.00025 if level == 5 else 0.005,
            "vit": 0.001 if level == 5 else 0.01,
            "efficientnet": 0.01,
            "mobilenet-conv": 0.001,
            "mobilenet-hybrid": 0.001,
            "vit-s": 0.0005,  # severity level 1 & 5
        },
        "eta": {
            "resnet50": 0.00025 if level == 5 else 0.001,
            "vit": 0.001 if level == 5 else 0.002,
            "efficientnet": 0.01,
            "mobilenet-conv": 0.001,
            "mobilenet-hybrid": 0.001,
            "vit-s": 0.0005,  # severity level 1 & 5
        },
        "sar": {
            "resnet50": 0.00025 if level == 5 else 0.01,
            "vit": 0.001,
            "efficientnet": 0.01,
            "mobilenet-conv": 0.001,
            "mobilenet-hybrid": 0.001,
            "vit-s": 0.001,  # severity level 1 & 5
        },
        "ltta": {"resnet50": 0.05 if level == 5 else 0.001},
        "oracle_0.1": {
            "resnet50": 0.001 if level == 5 else 0.01,
            "vit": 0.0001 if level == 5 else 1e-05,
            "vit-s": 0.0005 if level == 5 else 0.0001,
            "efficientnet": 0.01,
            "mobilenet-conv": 0.0001,
            "mobilenet-hybrid": 0.0001,
        },
        "oracle_0.01": {
            "resnet50": 0.0005 if level == 5 else 0.0001,
            "vit": 0.0001 if level == 5 else 1e-05,
            "efficientnet": 0.0001,
            "vit-s": 0.0005,  # severity level 1 & 5
        },
        "lame": {
            "resnet50": None,
            "vit": None,
            "vit-s": None,
        },
        "foa": {
            "vit": None,
            "vit-s": None,
        },
        "baseline": {
            "resnet50": None,
            "vit": None,
            "efficientnet": None,
            "mobilenet-conv": None,
            "mobilenet-hybrid": None,
            "vit-s": None,
        },
    }
    if method_name in LR_CONFIG and model in LR_CONFIG[method_name]:
        return LR_CONFIG[method_name][model]
    else:
        return lr


def setup_tta(args, method_name, base_model, device):
    model = copy.deepcopy(base_model).to(device)
    lr = get_lr(args.model, method_name, args.level, args.lr)

    if args.method == "baseline":
        return model, None

    elif args.method == "lame":
        return LAMEWrapper(model), None

    elif args.method == "bn":
        model = tent.configure_model(model)
        return BNWrapper(model), None

    elif args.method == "tent":
        model = tent.configure_model(model)
        params, param_names = tent.collect_params(model)
        print(f"Adapting {len(params)} params")
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        return tent.Tent(model, optimizer), None

    elif args.method == "eta":
        model = eata.configure_model(model)
        params, param_names = eata.collect_params(model)
        print(f"Adapting {len(params)} params")
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        return eata.EATA(model, optimizer, e_margin=math.log(1000) * 0.40), None

    elif args.method == "eata":
        model = eata.configure_model(model)
        params, param_names = eata.collect_params(model)
        x_clean, y_clean = load_imagenet(
            n_examples=2000,
            data_dir=args.imagenet,
        )
        fisher_dataset = TensorDataset(x_clean, y_clean)
        fisher_loader = DataLoader(
            fisher_dataset, batch_size=args.batch_size, shuffle=False
        )
        print(f"Adapting {len(params)} params")
        ewc_optimizer = torch.optim.SGD(params, 0.001)
        fishers = {}
        train_loss_fn = nn.CrossEntropyLoss().to(device)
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
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        return eata.EATA(
            model,
            optimizer,
            fishers,
            fisher_alpha=2000.0,
            e_margin=math.log(1000) * 0.40,
            d_margin=0.05,
        ), None
        
    elif args.method == "sar":
        model = sar.configure_model(model)
        params, param_names = sar.collect_params(model)
        print(f"Adapting {len(params)} params")
        base_optimizer = torch.optim.SGD
        optimizer = SAM(params, base_optimizer, lr=lr, momentum=0.9)
        return sar.SAR(model, optimizer, margin_e0=math.log(1000) * 0.40), None
        
    elif args.method == "ltta":
        kernel_size = 3
        level = 2
        model = timm.create_model(
            "resnet50_dwt_se",
            dwt_kernel_size=[kernel_size, kernel_size, kernel_size],
            dwt_level=[level, level, level],
            dwt_bn=[1, 321, 0],
            pretrained=False,
        ).to(device)
        optimizer = torch.optim.SGD(
            [p for n, p in model.named_parameters() if "dwt" in n], lr=lr, momentum=0.9
        )
        ### TODO: add command to install warmup ckpt automatically
        warmup_ckpt = ".ckpts/ResNet50/L_TTA.pth.tar"
        ckpt = torch.load(warmup_ckpt, map_location=device, weights_only=False)
        sd = ckpt["state_dict"]
        model.load_state_dict(sd, strict=False)
        return LTTAWrapper(model, optimizer)

    elif args.method == "foa":
        model.eval()
        model.requires_grad_(False)
        model = PromptViT(model, 3).to(device)
        model = FOA(model=model, fitness_lambda=0.4, popsize=args.foa_popsize)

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
            root="{args.imagenet}/val", transform=transform_clean
        )

        indices = list(range(200))
        clean_subset = torch.utils.data.Subset(clean_dataset, indices)

        foa_loader = DataLoader(
            clean_subset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        model.obtain_origin_stat(foa_loader)

        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"Trainable: {name}, shape: {param.shape}")
        return model, None

    elif args.method == "oracle":
        return model.train(), None

    else:
        raise ValueError(f"Unknown method: {args.method}")


class BNWrapper(nn.Module):
    """Test-time BN: batch statistics, no parameter updates, forward only."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, x):
        return self.model(x)

    @torch.no_grad()
    def predict_no_adapt(self, x):
        return self.model(x)


class LTTAWrapper(nn.Module):
    def __init__(self, model, optimizer):
        super().__init__()
        self.model, self.optimizer = model, optimizer

    def forward(self, x):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        out = self.model(x, is_test=True)
        loss = self.model.get_nll_loss().mean()
        loss.backward()
        self.optimizer.step()
        return out

    @torch.no_grad()
    def predict_no_adapt(self, x):
        self.model.train()
        return self.model(x, is_test=True)


class LAMEWrapper(nn.Module):
    def __init__(self, model, knn=5, bound_lambda=1.0):
        super().__init__()
        self.model = model.eval()
        self.knn, self.bound_lambda = knn, bound_lambda

    @torch.no_grad()
    def forward(self, x):
        return run_lame_adaptation(
            self.model, x, knn=self.knn, bound_lambda=self.bound_lambda
        )

    @torch.no_grad()
    def predict_no_adapt(self, x):
        return self.model(x)
