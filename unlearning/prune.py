import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils import prune
from ar import train_utils, made
from unlearning import sparsegpt
from unlearning.TransTailor import filter_score


def check_sparsity(model):
    sum_list = 0
    zero_sum = 0
    mask_sum = 0
    for name, m in model.named_modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            mask_sum = mask_sum + float(torch.sum(m.mask == 0))
            sum_list = sum_list + float(m.weight.nelement())
            zero_sum = zero_sum + float(torch.sum((m.mask * m.weight  == 0)))

    if zero_sum:
        remain_weight_ratie = 100 * (1 - zero_sum / sum_list)
        print("* mask = ", 100 * mask_sum / sum_list, "%")
        print("* remain weight ratio = ", 100 * (1 - zero_sum / sum_list), "%")
    else:
        print("no weight for calculating sparsity")
        remain_weight_ratie = None

    return remain_weight_ratie

def check_sparsity_face(model):
    sum_list = 0
    zero_sum = 0
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            sum_list = sum_list + float(m.weight.nelement())
            zero_sum = zero_sum + float(torch.sum((m.weight  == 0)))

    if zero_sum:
        remain_weight_ratie = 100 * (1 - zero_sum / sum_list)
        print("* remain weight ratio = ", 100 * (1 - zero_sum / sum_list), "%")
    else:
        print("no weight for calculating sparsity")
        remain_weight_ratie = None

    return remain_weight_ratie

def global_prune(model, dataloader, ratio, method="synflow"):
    iteration_number = (
        100  # In SynFlow Paper, an iteration number of 100 performs well
    )
    each_ratio = 1 - (1 - ratio) ** (1 / iteration_number)
    # for i, m in enumerate(model.modules()):
    #     if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
    #         pd.DataFrame(m.weight.cpu().detach().numpy()).to_csv(
    #             f"{m}_0_weight_{i}.csv", index=False)
    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            prune.custom_from_mask(m, name="weight", mask=m.mask)
    if method == "sparsegpt":
        sparsegpt.opt_sequential(model, dataloader)
        return
    elif method == "filter_score":
        score_dict = filter_score(model, dataloader)
        prune.global_unstructured(
            parameters=score_dict.keys(),
            pruning_method=prune.L1Unstructured,
            amount=ratio,
            importance_scores=score_dict,
        )
        return
    for j in range(iteration_number):

        if method == "synflow":
            score_dict = synflow_score(model, dataloader)
        elif method == "synflow_grad":
            score_dict = synflow_grad_score(model, dataloader)
        elif method == "opt_iter":
            score_dict = opt_iter_score(model, dataloader)
        elif method == "opt_iter_grad":
            score_dict = opt_iter_grad_score(model, dataloader)
        else:
            raise ValueError("Invalid method")

        prune.global_unstructured(
            parameters=score_dict.keys(),
            pruning_method=prune.L1Unstructured,
            amount=each_ratio,
            importance_scores=score_dict,
        )
        # for i, m in enumerate(model.modules()):
        #     if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
        #         pd.DataFrame(m.weight.cpu().detach().numpy()).to_csv(
        #             f"{m}_{j}_weight_{i}.csv", index=False)
    # for i, m in enumerate(model.modules()):
    #     if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
    #         prune.remove(m, "weight")
    # for i, m in enumerate(model.modules()):
    #     if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
    #         pd.DataFrame(m.weight.cpu().detach().numpy()).to_csv(
    #             f"{m}_99_weight_{i}.csv", index=False)

    # col = {}
    # row = {}
    # for i, key in enumerate(score_dict.keys()):
    #     x = score_dict[key].mean(dim=0).cpu().detach().numpy()
    #     # 每列的平均值
    #     pd.Series(x).to_csv(f"{key}_{i}_col.csv", index=False)
    #     # 每行的平均值
    #     y = score_dict[key].mean(dim=1).cpu().detach().numpy()
    #     pd.Series(y).to_csv(f"{key}_{i}_row.csv", index=False)
    print("prune ok")


def step(model, xb):
    if isinstance(xb, list):
        # This happens if using data.TensorDataset.
        assert len(xb) == 1, xb
        xb = xb[0]
    xb = xb.float().to(train_utils.get_device(), non_blocking=True)
    xbhat = None
    model_logits = []
    for i in range(1):
        if hasattr(model, 'update_masks'):
            # We want to update_masks even for first ever batch.
            model.update_masks()

        model_out = model(xb)
        model_logits.append(model_out)
        if xbhat is None:
            xbhat = torch.zeros_like(model_out)
        xbhat += model_out
    xbhat += model_out

    loss = model.nll(xbhat, xb).mean()
    return loss


def synflow_score(model, dataloader):
    torch.set_grad_enabled(True)
    model.train()
    score_dict = {}
    model.zero_grad()
    loader = torch.utils.data.DataLoader(dataloader, batch_size=100)
    xb = next(iter(loader))
    loss = step(model, xb)
    loss.backward()

    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            # weight在第一次剪枝后就不是原始的weight了，被mask，原始的weight保存在weight_orig中，grad也存在了weight_orig.grad中
            grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
            score_dict[(m, "weight")] = (grad * m.weight).abs()
    model.zero_grad()
    return score_dict


def synflow_grad_score(model, dataloader):
    torch.set_grad_enabled(True)
    model.train()
    score_dict = {}
    model.zero_grad()
    loader = torch.utils.data.DataLoader(dataloader, batch_size=100)
    xb = next(iter(loader))
    loss = step(model, xb)
    loss.backward()

    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
            score_dict[(m, "weight")] = (grad).abs()
    model.zero_grad()
    return score_dict


def opt_iter_score(model, dataloader):
    @torch.no_grad()
    def linearize(model):
        signs = {}
        for name, param in model.state_dict().items():
            signs[name] = torch.sign(param)
            # param.abs_()
        return signs

    @torch.no_grad()
    def nonlinearize(model, signs):
        # model.float()
        for name, param in model.state_dict().items():
            param.mul_(signs[name])
    torch.set_grad_enabled(True)
    opt = torch.optim.Adam(list(model.parameters()), 0.005)
    model.train()
    score_dict = {}
    signs = linearize(model)

    loader = torch.utils.data.DataLoader(dataloader, batch_size=100)
    for idx, xb in enumerate(loader):
        loss = step(model, xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"idx: {idx}, loss: {loss.item()}")

        if idx > 5:
            break

    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
            score_dict[(m, "weight")] = (grad * m.weight).abs()
    model.zero_grad()
    nonlinearize(model, signs)
    return score_dict


def opt_iter_grad_score(model, dataloader):
    @torch.no_grad()
    def linearize(model):
        signs = {}
        for name, param in model.state_dict().items():
            signs[name] = torch.sign(param)
            # param.abs_()
        return signs

    @torch.no_grad()
    def nonlinearize(model, signs):
        # model.float()
        for name, param in model.state_dict().items():
            param.mul_(signs[name])
    torch.set_grad_enabled(True)
    signs = linearize(model)
    opt = torch.optim.Adam(list(model.parameters()), 0.005)
    model.train()
    score_dict = {}

    loader = torch.utils.data.DataLoader(dataloader, batch_size=100)
    # xb = next(iter(loader))
    for idx, xb in enumerate(loader):
        loss = step(model, xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"idx: {idx}, loss: {loss.item()}")

        if idx > 5:
            break

    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            # weight在第一次剪枝后就不是原始的weight了，被mask，原始的weight保存在weight_orig中，grad也存在了weight_orig.grad中
            grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
            score_dict[(m, "weight")] = (grad).abs()
    model.zero_grad()
    nonlinearize(model, signs)
    return score_dict
