import time
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import prune
from torch import nn
from ar import train_utils
import torch

    
def calc_importance(model, remain_dataset, deleted_dataset, remain_score_dict, deleted_score_dict, join_name):
    mean, std = remain_dataset.mean, remain_dataset.std
    remain_dataset.sampler_distribution()
    mins = remain_dataset.get_order_mins()
    split = join_name.split('-')
    folder_name = '-'.join([split[0], split[1], split[3]]) if len(split) > 4 else '-'.join([split[0], split[2]])

    distribution = np.load(f"./cache/{folder_name}/distribution_raw_no_discretize.npy", allow_pickle=True)
    dis = []
    for d in distribution:
        d = d / np.sum(d)
        d = torch.tensor(d).to(train_utils.get_device())
        dis.append(d)

    distribution = np.load(f"./cache/{join_name}/distribution_raw_no_discretize.npy", allow_pickle=True)
    Qs = []
    weights = []
    for d in distribution:
        d = d / np.sum(d)
        d = torch.tensor(d).to(train_utils.get_device())
        Qs.append(d)
    
    for i, q in enumerate(Qs):
        w = (torch.abs(dis[i] - q) + 1e-10) / (q + 1e-10)
        w *= dis[i] > 0
        weights.append(w)
    
    torch.set_grad_enabled(True)
    model.train()

    remain_dataset_loader = torch.utils.data.DataLoader(remain_dataset, batch_size=100)
    loader = torch.utils.data.DataLoader(deleted_dataset, batch_size=100)
    if not hasattr(deleted_dataset, 'sampler'):
        return deleted_score_dict, remain_score_dict
    for idx, (rxb, dxb) in enumerate(zip(remain_dataset_loader, loader)):    
        rxb = rxb.float().to(train_utils.get_device(), non_blocking=True)

        cur_weights = torch.zeros_like(dxb, dtype=torch.float32, device=train_utils.get_device())
        for i in range(rxb.size(1)):
            xb_ = (rxb[:, i] * std[i] + mean[i]- mins[i]).to(torch.long)
            cur_weights[:, i] = weights[i][xb_]
        cur_weights = cur_weights.sum(dim=1)
        model.zero_grad()
        log_density = model.log_prob(rxb)
        loss = -torch.mean(log_density)
        loss.backward()

        for m in model.modules():
            if isinstance(m, nn.Linear):
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                remain_score_dict[(m, "weight")] += (grad.clone()).pow(2)

        dxb = dxb.float().to(train_utils.get_device(), non_blocking=True)
        
        model.zero_grad()
        cur_weights = torch.zeros_like(dxb, dtype=torch.float32, device=train_utils.get_device())
        for i in range(dxb.size(1)):
            xb_ = (dxb[:, i] * std[i] + mean[i]- mins[i]).to(torch.long)
            cur_weights[:, i] = weights[i][xb_]
        log_density = model.log_prob(dxb)
        loss = -torch.mean(log_density)
        loss = loss * cur_weights
        loss = -torch.mean(log_density)
        loss.backward()

        for m in model.modules():
            if isinstance(m, nn.Linear):
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                deleted_score_dict[(m, "weight")] += (grad.clone()).pow(2)
        if idx > 50:
            break
    return deleted_score_dict, remain_score_dict


def modify_weight(model, remain_dataset, DELETED_dataset_map, join_name, ratio, pruneInput, lambd=1, alpha=1, iter=False):
    prune_number = len(DELETED_dataset_map)
    per_ratio = ratio / prune_number
    remain_dataset.setRangeOffsetFn(pruneInput)
    # global_prune(model, remain_dataset, ratio)
    start = time.time()
    for name, deleted_dataset in DELETED_dataset_map.items():
        print(name)
        deleted_dataset.setRangeOffsetFn(pruneInput)
        deleted_score_dict = {}
        remain_score_dict = {}
        for m in model.modules():
            if isinstance(m, nn.Linear):
                deleted_score_dict[(m, "weight")] = torch.zeros_like(m.weight)
                remain_score_dict[(m, "weight")] = torch.zeros_like(m.weight)
        deleted_score_dict, remain_score_dict = calc_importance(model, remain_dataset, deleted_dataset, remain_score_dict, deleted_score_dict, join_name)
        ssd_prune(remain_score_dict, deleted_score_dict, per_ratio, only_deleted=True)
    print(f"calc importance time: {time.time() - start:.2f}s")    

def ssd_prune(remain_score_dict, deleted_score_dict, ratio, only_deleted=False):
    score_dict = {}
    for k in deleted_score_dict.keys():
        if only_deleted:
            score_dict[k] = 1 / deleted_score_dict[k]
        else:
            score_dict[k] = remain_score_dict[k] / deleted_score_dict[k]
    prune.global_unstructured(
            parameters=score_dict.keys(),
            pruning_method=prune.L1Unstructured,
            amount=ratio,
            importance_scores=score_dict,
        )


def global_prune(model, dataloader, ratio):
    iteration_number = 100
    each_ratio = 1 - (1 - ratio) ** (1 / iteration_number)
    for j in range(iteration_number):
        score_dict = opt_iter_grad_score(model, dataloader)
        prune.global_unstructured(
            parameters=score_dict.keys(),
            pruning_method=prune.L1Unstructured,
            amount=each_ratio,
            importance_scores=score_dict,
        )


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
        xb = xb.float().to(train_utils.get_device(), non_blocking=True)
        log_density = model.log_prob(xb)
        loss = -torch.mean(log_density)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"idx: {idx}, loss: {loss.item()}")

        if idx > 5:
            break

    for m in model.modules():
        if isinstance(m, nn.Linear):
            # weight在第一次剪枝后就不是原始的weight了，被mask，原始的weight保存在weight_orig中，grad也存在了weight_orig.grad中
            grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
            score_dict[(m, "weight")] = (grad).abs()
    model.zero_grad()
    nonlinearize(model, signs)
    return score_dict
