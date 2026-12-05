import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn

from methods import (
    PromptViT,
)
from methods.sar.eata import update_model_probs
from methods.sar.tent import softmax_entropy


# CREDIT: official EATA repo
def forward_and_adapt_eata_zeus(
    x,
    model,
    optimizer,
    e_margin,
    monitor,
    fishers=None,
    current_model_probs=None,
    fisher_alpha=50.0,
    d_margin=0.05,
    num_samples_update=0,
):

    # ── 1. Forward pass ──────────────────────────────────────
    monitor.begin_window("forward")
    outputs = model(x)
    torch.cuda.synchronize()
    forward_m = monitor.end_window("forward")

    # ── 2. Entropy filtering (CPU-bound, but measure anyway) ─
    monitor.begin_window("method_specific")
    entropys = softmax_entropy(outputs)
    filter_ids_1 = torch.where(entropys < e_margin)
    ids1 = filter_ids_1
    ids2 = torch.where(ids1[0] > -0.1)
    entropys = entropys[filter_ids_1]

    # ── 3. Redundancy filtering ──────────────────────────────
    if current_model_probs is not None:
        cosine_similarities = F.cosine_similarity(
            current_model_probs.unsqueeze(dim=0),
            outputs[filter_ids_1].softmax(1),
            dim=1,
        )
        filter_ids_2 = torch.where(torch.abs(cosine_similarities) < d_margin)
        entropys = entropys[filter_ids_2]
        ids2 = filter_ids_2
        updated_probs = update_model_probs(
            current_model_probs, outputs[filter_ids_1][filter_ids_2].softmax(1)
        )
    else:
        updated_probs = update_model_probs(
            current_model_probs, outputs[filter_ids_1].softmax(1)
        )
    coeff = 1 / (torch.exp(entropys.clone().detach() - e_margin))
    entropys = entropys.mul(coeff)
    torch.cuda.synchronize()

    loss = entropys.mean(0)
    if fishers is not None:
        ewc_loss = 0
        for name, param in model.named_parameters():
            if name in fishers:
                ewc_loss += (
                    fisher_alpha
                    * (fishers[name][0] * (param - fishers[name][1]) ** 2).sum()
                )
        loss += ewc_loss
    torch.cuda.synchronize()
    method_m = monitor.end_window("method_specific")

    # ── 5. Backward pass ─────────────────────────────────────
    monitor.begin_window("backward")
    if x[ids1][ids2].size(0) != 0:
        loss.backward()
    torch.cuda.synchronize()
    backward_m = monitor.end_window("backward")

    # ── 6. Optimizer step ────────────────────────────────────
    monitor.begin_window("optimizer")
    if x[ids1][ids2].size(0) != 0:
        optimizer.step()
    optimizer.zero_grad()
    torch.cuda.synchronize()
    opt_m = monitor.end_window("optimizer")

    return (
        outputs,
        entropys.size(0),
        filter_ids_1[0].size(0),
        updated_probs,
        {
            "forward": forward_m.total_energy,
            "method_specific": method_m.total_energy,
            "backward": backward_m.total_energy,
            "optimizer": opt_m.total_energy,
        },
    )


# CREDIT: official SAR repo
def update_ema(ema, new_data):
    if ema is None:
        return new_data
    else:
        with torch.no_grad():
            return 0.9 * ema + (1 - 0.9) * new_data


def forward_and_adapt_sar_zeus(
    x, model, optimizer, monitor, margin, reset_constant=0.2, ema=None
):
    """Forward and adapt model input data.
    Measure entropy of the model prediction, take gradients, and update params.
    """
    optimizer.zero_grad()
    # forward
    monitor.begin_window("forward")
    outputs = model(x)
    torch.cuda.synchronize()
    forward_m = monitor.end_window("forward")
    # adapt
    # filtering reliable samples/gradients for further adaptation; first time forward
    monitor.begin_window("method_specific")
    entropys = softmax_entropy(outputs)
    filter_ids_1 = torch.where(entropys < margin)
    entropys = entropys[filter_ids_1]
    loss = entropys.mean(0)
    torch.cuda.synchronize()
    method_m = monitor.end_window("method_specific")

    monitor.begin_window("backward_1")
    loss.backward()
    torch.cuda.synchronize()
    backward1_m = monitor.end_window("backward_1")

    monitor.begin_window("sam_forward")
    optimizer.first_step(
        zero_grad=True
    )  # compute \hat{\epsilon(\Theta)} for first order approximation, Eqn. (4)
    entropys2 = softmax_entropy(model(x))
    entropys2 = entropys2[filter_ids_1]  # second time forward
    loss_second_value = entropys2.clone().detach().mean(0)
    filter_ids_2 = torch.where(
        entropys2 < margin
    )  # here filtering reliable samples again, since model weights have been changed to \Theta+\hat{\epsilon(\Theta)}
    loss_second = entropys2[filter_ids_2].mean(0)
    if not np.isnan(loss_second.item()):
        ema = update_ema(
            ema, loss_second.item()
        )  # record moving average loss values for model recovery
    torch.cuda.synchronize()
    sam_forward_m = monitor.end_window("sam_forward")

    monitor.begin_window("backward_2")
    # second time backward, update model weights using gradients at \Theta+\hat{\epsilon(\Theta)}
    loss_second.backward()
    torch.cuda.synchronize()
    backward2_m = monitor.end_window("backward_2")

    monitor.begin_window("optimizer")
    optimizer.second_step(zero_grad=True)
    torch.cuda.synchronize()
    opt_m = monitor.end_window("optimizer")

    monitor.begin_window("model_recovery")
    # perform model recovery
    reset_flag = False
    if ema is not None:
        if ema < 0.2:
            print("ema < 0.2, now reset the model")
            reset_flag = True
    torch.cuda.synchronize()
    recovery_m = monitor.end_window("model_recovery")

    return (
        outputs,
        ema,
        reset_flag,
        {
            "forward": forward_m.total_energy + sam_forward_m.total_energy,
            "method_specific": method_m.total_energy + recovery_m.total_energy,
            "backward": backward1_m.total_energy + backward2_m.total_energy,
            "optimizer": opt_m.total_energy,
        },
    )


def foa_forward_zeus(self, x, monitor):
    """calculating shift direction, Eqn. (8)"""
    monitor.begin_window("ms_pre")
    shift_vector = self._get_shift_vector()

    self.best_loss, self.best_outputs, batch_means = np.inf, None, []

    """Sampling from CMA-ES and evaluate the new solutions.
    Note that we also compare the current solutions with the previous best one"""
    monitor.end_window("ms_pre")
    monitor.begin_window("forward")
    prompts, losses = self.es.ask() + [self.best_prompts.detach().flatten().cpu()], []
    for j, prompt in enumerate(prompts):
        self.model.prompts = torch.nn.Parameter(
            torch.tensor(prompt, dtype=torch.float)
            .reshape_as(self.model.prompts)
            .cuda()
        )
        self.model.prompts.requires_grad_(False)

        outputs, loss, batch_mean = forward_and_get_loss(
            x, self.model, self.fitness_lambda, self.train_info, shift_vector, None
        )
        batch_means.append(batch_mean[-768:].unsqueeze(0))
        del batch_mean

        if self.best_loss > loss.item():
            self.best_prompts = self.model.prompts
            self.best_loss = loss.item()
            self.best_outputs = outputs
            outputs = None
        losses.append(loss.item())
        del outputs
    torch.cuda.synchronize()
    forward_m = monitor.end_window("forward")

    monitor.begin_window("ms_post")
    """CMA-ES updates, Eqn. (6)"""
    self.es.tell(prompts, losses)
    torch.cuda.synchronize()

    """Update overall test statistics, Eqn. (9)"""
    batch_means = torch.cat(batch_means, dim=0).mean(0)
    self._update_hist(batch_means)
    method_m = monitor.end_window("ms_post")
    return self.best_outputs, {
        "forward": forward_m.total_energy,
        "method_specific": method_m.total_energy,
    }


criterion_mse = nn.MSELoss(reduction="none").cuda()


def forward_and_get_loss(
    images, model: PromptViT, fitness_lambda, train_info, shift_vector, imagenet_mask
):
    features = model.layers_cls_features_with_prompts(images)

    """discrepancy loss for Eqn. (5)"""
    batch_std, batch_mean = torch.std_mean(features, dim=0)
    std_mse, mean_mse = (
        criterion_mse(batch_std, train_info[0]),
        criterion_mse(batch_mean, train_info[1]),
    )
    # NOTE: $lambda$ should be 0.2 for ImageNet-R!!
    discrepancy_loss = (
        fitness_lambda * (std_mse.sum() + mean_mse.sum()) * images.shape[0] / 64
    )

    cls_features = features[:, -768:]  # the feature of classification token
    output = model.vit.head(cls_features)

    """entropy loss for Eqn. (5)"""
    if imagenet_mask is not None:
        output = output[:, imagenet_mask]
    entropy_loss = softmax_entropy(output).sum()
    loss = discrepancy_loss + entropy_loss

    """activation shifting, Eqn. (7)"""
    if shift_vector is not None:
        output = model.vit.head(cls_features + 1.0 * shift_vector)
        if imagenet_mask is not None:
            output = output[:, imagenet_mask]

    return output, loss, batch_mean


def run_lame_adaptation_zeus(
    model, inputs, monitor, knn=5, max_steps=100, bound_lambda=1.0
):
    monitor.begin_window("forward")
    with torch.no_grad():
        if isinstance(model, timm.models.VisionTransformer):
            spatial_feats = model.forward_features(inputs)
            feats = spatial_feats[:, 0, :]
            feats = F.normalize(feats, p=2, dim=-1)
            logits = model.forward_head(spatial_feats)
        elif isinstance(model, (timm.models.ResNet)):  # , EfficientNet)):
            spatial_feats = model.forward_features(inputs)
            logits = model.forward_head(spatial_feats)  # [N, K]
            feats = model.forward_head(spatial_feats, pre_logits=True)  # [N, D]
        probas = F.softmax(logits, dim=-1)
    torch.cuda.synchronize()
    forward_m = monitor.end_window("forward")

    monitor.begin_window("method_specific")
    N = feats.size(0)
    feats_norm = F.normalize(feats, p=2, dim=-1)

    dist = torch.norm(feats_norm.unsqueeze(0) - feats_norm.unsqueeze(1), dim=-1, p=2)
    n_neighbors = min(knn + 1, N)
    knn_index = dist.topk(n_neighbors, dim=-1, largest=False).indices[:, 1:]

    kernel = torch.zeros(N, N, device=inputs.device)
    kernel.scatter_(dim=-1, index=knn_index, value=1.0)
    kernel = 0.5 * (kernel + kernel.t())

    unary = -torch.log(probas + 1e-10)
    Y = (-unary).softmax(-1)

    oldE = float("inf")
    degree = kernel.sum(dim=1, keepdim=True).clamp(min=1e-10)
    kernel_norm = kernel / degree
    for i in range(max_steps):
        pairwise = bound_lambda * kernel @ Y
        exponent = -unary + pairwise
        Y = exponent.softmax(-1)

        E = (
            (unary * Y - bound_lambda * pairwise * Y + Y * torch.log(Y.clip(1e-20)))
            .sum()
            .item()
        )

        if i > 1 and abs(E - oldE) <= 1e-8 * abs(oldE):
            break
        oldE = E
    method_m = monitor.end_window("method_specific")
    energy = {
        "forward": forward_m.total_energy,
        "backward": 0.0,
        "optimizer": 0.0,
        "method_specific": method_m.total_energy,
    }

    return Y, energy
