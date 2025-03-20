import itertools
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.nn.utils import prune
from ar import train_utils, made


def filter_score(model, dataloader, learning_rate=0.005, momentum=0.9):
    # init filter score
    filter_score = {}

    def hook_fn(module, input, output):
        # output 有batch维度
        return output * filter_score[module].unsqueeze(0)
    handles = []
    for name, layer in model.named_modules():
        if isinstance(layer, made.MaskedLinear):
            filter_score[layer] = torch.rand((layer.out_features), requires_grad=True, device=layer.weight.device)
            handles = [layer.register_forward_hook(hook_fn)]

    # train filter score
    for param in model.parameters():
        param.requires_grad = False

    params_to_optimize = itertools.chain(filter_score[sf] for sf in filter_score.keys())
    optimizer_alpha = torch.optim.SGD(params_to_optimize, lr=learning_rate, momentum=momentum)
    loader = torch.utils.data.DataLoader(dataloader, batch_size=100)
    for i, xb in enumerate(loader):
        xb = xb.float().to(train_utils.get_device(), non_blocking=True)
        optimizer_alpha.zero_grad()
        xb.requires_grad = False
        if hasattr(model, 'update_masks'):
            model.update_masks()
        model_out = model(xb)
        loss = model.nll(model_out, xb).mean()
        loss.backward()
        optimizer_alpha.step()
        print(f"idx: {i}, loss: {loss.item()}")
        if i > 500:
            break
    for h in handles:
        h.remove()
    for param in model.parameters():
        param.requires_grad = True
    xb = next(iter(loader))
    xb = xb.float().to(train_utils.get_device(), non_blocking=True)
    xb.requires_grad = True
    model_out = model(xb)
    loss = model.nll(model_out, xb).mean()
    loss.backward()

    importance_scores = {}
    for name, layer in model.named_modules():
        if isinstance(layer, made.MaskedLinear):
            importance_scores[(layer, "weight")] = (layer.weight * torch.softmax(filter_score[layer], 0).unsqueeze(-1)).abs()
    return importance_scores
