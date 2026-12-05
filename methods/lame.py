import torch
import torch.nn.functional as F
import timm.models
from timm.models.efficientnet import EfficientNet

def run_lame_adaptation(model, inputs, knn=5, max_steps=100, bound_lambda=1.0):
    with torch.no_grad():
        if isinstance(model, timm.models.VisionTransformer):
            spatial_feats = model.forward_features(inputs)
            feats = spatial_feats[:,0,:]
            feats = F.normalize(feats, p=2, dim=-1)
            logits = model.forward_head(spatial_feats)
        elif hasattr(model, "forward_head") and hasattr(model, "forward_features"):
            spatial_feats = model.forward_features(inputs)
            logits = model.forward_head(spatial_feats)                    # [N, K]
            feats  = model.forward_head(spatial_feats, pre_logits=True)  # [N, D]
        probas = F.softmax(logits, dim=-1)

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

    oldE = float('inf')
    degree = kernel.sum(dim=1, keepdim=True).clamp(min=1e-10)
    kernel_norm = kernel / degree
    for i in range(max_steps):
        pairwise = bound_lambda * kernel @ Y
        exponent = -unary + pairwise
        Y = exponent.softmax(-1)

        E = (unary * Y - bound_lambda * pairwise * Y + 
             Y * torch.log(Y.clip(1e-20))).sum().item()

        if i > 1 and abs(E - oldE) <= 1e-8 * abs(oldE):
            break
        oldE = E

    return Y
