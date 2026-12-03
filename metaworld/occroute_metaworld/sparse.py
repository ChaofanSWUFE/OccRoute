import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .evaluate import features, predict
from .protocol import KEEP_RATIO


class TopKMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, occupied):
        flat = scores.reshape(-1)
        if occupied is None:
            free_count = flat.numel()
            eligible = flat
        else:
            used = occupied.reshape(-1)
            free_count = int((~used).sum().item())
            if free_count == 0:
                return torch.zeros_like(scores)
            eligible = flat.masked_fill(used, -torch.inf)
        k = max(1, int(round(KEEP_RATIO * free_count)))
        threshold = torch.topk(eligible, k=k, largest=True, sorted=True).values[-1]
        mask = eligible >= threshold
        if occupied is not None:
            mask &= ~used
        return mask.view_as(scores).to(dtype=scores.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class SparseLinear(nn.Linear):
    def __init__(self, dense):
        # 先初始化线性层，随后再覆盖权重；保留原始随机数调用顺序。
        super().__init__(dense.in_features, dense.out_features)
        self.score = nn.Parameter(torch.empty_like(self.weight))
        self.bias_score = nn.Parameter(torch.empty_like(self.bias))
        self.reset_scores()
        with torch.no_grad():
            self.weight.copy_(dense.weight)
            self.bias.copy_(dense.bias)
        self.occupied = (None, None)
        self.active = None

    def reset_scores(self):
        nn.init.kaiming_uniform_(self.score, a=5**0.5)
        bound = 1.0 / self.in_features**0.5
        nn.init.uniform_(self.bias_score, -bound, bound)

    def masks(self):
        if self.active is not None:
            return self.active
        return (TopKMask.apply(self.score.abs(), self.occupied[0]),
                TopKMask.apply(self.bias_score.abs(), self.occupied[1]))

    def forward(self, x):
        weight, bias = self.masks()
        return F.linear(x, self.weight * weight, self.bias * bias)


def build_model(device, seed):
    torch.manual_seed(seed)
    blocks = []
    for i, (source, target) in enumerate(((42, 256), (256, 256), (256, 4))):
        linear = nn.Linear(source, target)
        bound = math.sqrt(0.1 / ((source + target) / 2))
        with torch.no_grad():
            linear.weight.uniform_(-bound, bound)
            linear.bias.zero_()
        blocks.append(nn.Sequential(linear, nn.LayerNorm(target), nn.ReLU()) if i < 2
                      else nn.Sequential(linear, nn.Tanh()))
    for block in blocks:
        block[0] = SparseLinear(block[0])
    return nn.Sequential(*blocks).to(device)


def begin_occurrence(model, occupied, stage):
    model.train()
    for i, block in enumerate(model):
        layer = block[0]
        layer.active = None
        layer.occupied = occupied[i] if occupied else (None, None)
        if stage:
            layer.reset_scores()


@torch.no_grad()
def collect_masks(model):
    return [tuple(mask.bool() for mask in block[0].masks()) for block in model]


def freeze_snapshot(model, occupied):
    if not occupied:
        return []
    protected = []
    for block, (weight, bias) in zip(model, occupied):
        layer = block[0]
        for value, mask in ((layer.weight, weight), (layer.bias, bias)):
            protected.append((value, value.detach().clone(), mask))
        if isinstance(block[1], nn.LayerNorm):
            protected.extend((param, param.detach().clone(), None) for param in block[1].parameters())
    return protected


def protected_step(model, optimizer, occupied):
    frozen = freeze_snapshot(model, occupied)
    for param, _, mask in frozen:
        if param.grad is not None:
            if mask is None:
                param.grad.zero_()
            else:
                param.grad.masked_fill_(mask, 0)
    optimizer.step()
    # 即使优化器保有动量，旧连接和 LayerNorm 参数也必须保持不变。
    with torch.no_grad():
        for param, before, mask in frozen:
            param.copy_(before if mask is None else torch.where(mask, before, param))


def union_masks(occupied, masks):
    if not occupied:
        return masks
    overlap = any(bool((old & new).any()) for pair_old, pair_new in zip(occupied, masks)
                  for old, new in zip(pair_old, pair_new))
    if overlap:
        raise ValueError("Old and new occurrence masks overlap")
    return [tuple(old | new for old, new in zip(pair_old, pair_new))
            for pair_old, pair_new in zip(occupied, masks)]


@torch.no_grad()
def save_policy(model, masks, mean, std, observations, path):
    model.eval()
    parameters = {"obs_mean": mean, "obs_std": std}
    for i, (block, pair) in enumerate(zip(model, masks)):
        linear = block[0]
        linear.active = pair
        parameters[f"weight_{i}"] = (linear.weight * pair[0]).cpu().numpy()
        parameters[f"bias_{i}"] = (linear.bias * pair[1]).cpu().numpy()
        if i < 2:
            norm = block[1]
            parameters[f"ln_weight_{i}"] = norm.weight.detach().cpu().numpy()
            parameters[f"ln_bias_{i}"] = norm.bias.detach().cpu().numpy()
            parameters[f"ln_eps_{i}"] = np.asarray(norm.eps)
    x = torch.as_tensor((features(observations) - mean) / std, device=next(model.parameters()).device)
    expected = model(x).cpu().numpy()
    np.testing.assert_allclose(predict(parameters, observations), expected, rtol=1e-4, atol=1e-5)
    np.savez_compressed(path, **parameters, parity_observations=observations, parity_actions=expected)


def payload(copies, contexts, router):
    sizes = {
        "copy_weight_bytes": sum(p.numel() * p.element_size() for model in copies.values()
                                 for name, p in model.named_parameters() if not name.endswith("score")),
        "task_mask_bool_bytes": sum(mask.numel() * mask.element_size() for c in contexts
                                    for pair in c["masks"] for mask in pair),
        "task_normalizer_bytes": sum(c["mean"].nbytes + c["std"].nbytes for c in contexts),
        "routing_prototype_bytes": router.payload_bytes(),
    }
    return {**sizes, "copy_count": len(copies), "policy_tensor_bytes": sum(sizes.values())}
