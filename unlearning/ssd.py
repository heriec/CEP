import numpy as np
import pandas as pd
import torch
from torch.nn.utils import prune
from ar import made, train_utils


import torch

class LargeWeightUnstructured(prune.BasePruningMethod):

    PRUNING_TYPE = "unstructured"
    def __init__(self, amount):
        self.amount = amount

    def compute_mask(self, tensor, default_mask):
        importance_scores = tensor
        threshold = torch.quantile(importance_scores, 1 - self.amount)

        mask = torch.where(importance_scores >= threshold, torch.zeros_like(tensor), default_mask)
        return mask
    
def calc_importance(model, remain_dataset, deleted_dataset, remain_score_dict, deleted_score_dict, join_name):
    remain_dataset.sampler_distribution()
    split = join_name.split('-')
    folder_name = '-'.join([split[0], split[1], split[3]])

    distribution = np.load(f"./cache/{folder_name}/distribution_raw.npy", allow_pickle=True)
    dis = []
    for d in distribution:
        d = d / np.sum(d)
        d = torch.tensor(d).to(train_utils.get_device())
        dis.append(d)

    distribution = np.load(f"./cache/{join_name}/distribution_raw.npy", allow_pickle=True)
    Qs = []
    weights = []
    for d in distribution:
        d = d / np.sum(d)
        d = torch.tensor(d).to(train_utils.get_device())
        Qs.append(d)
    
    for i, q in enumerate(Qs):
        w = (torch.abs(dis[i] - q) + 1e-10) / (q + 1e-10)
        w *= dis[i] > 0
        weights.append(w.sum())
        # weights.append(1 + torch.nn.functional.softplus(w.sum()))
    
    print(weights)  
    torch.set_grad_enabled(True)
    model.train()

    remain_dataset_loader = torch.utils.data.DataLoader(remain_dataset, batch_size=100)
    loader = torch.utils.data.DataLoader(deleted_dataset, batch_size=100)
    for idx, (rxb, dxb) in enumerate(zip(remain_dataset_loader, loader)):    
        rxb = rxb.float().to(train_utils.get_device(), non_blocking=True)
        if hasattr(model, 'update_masks'):
            model.update_masks()
        model.zero_grad()
        rxbhat = model(rxb)
        loss = model.nll(rxbhat, rxb).mean()
        loss.backward()

        # weights = []
        # for i in range(model.nin):
        #     Q = torch.bincount(rxb[:, i].to(torch.long), minlength=len(distribution[i])).to(torch.float32)
        #     Q = Q / torch.sum(Q)
        #     w = (torch.abs(dis[i] - Q) + 1e-10) / (Q + 1e-10)
        #     w *= dis[i] > 0
        #     weights.append(w.sum())

        for m in model.modules():
            if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                remain_score_dict[(m, "weight")] += (grad.clone()).pow(2)

        dxb = dxb.float().to(train_utils.get_device(), non_blocking=True)
        if hasattr(model, 'update_masks'):
            model.update_masks()
        model.zero_grad()
        dxbhat = model(dxb)
        loss = model.nll(dxbhat, dxb, weights=weights).mean()
        loss.backward()

        for m in model.modules():
            if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                deleted_score_dict[(m, "weight")] += (grad.clone()).pow(2)


        if idx > 500:
            break
    return deleted_score_dict, remain_score_dict


def modify_weight(model, remain_dataset, DELETED_dataset_map, join_name, ratio, lambd=1, alpha=1, iter=False):
    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            prune.custom_from_mask(m, name="weight", mask=m.mask)
    
    prune_number = len(DELETED_dataset_map)
    per_ratio = ratio / prune_number
    for name, deleted_dataset in DELETED_dataset_map.items():
        print(name)
        if iter:
            iter_prune(model, remain_dataset, deleted_dataset, per_ratio)
        else:
            deleted_score_dict = {}
            remain_score_dict = {}
            for m in model.modules():
                if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                    deleted_score_dict[(m, "weight")] = torch.zeros_like(m.weight)
                    remain_score_dict[(m, "weight")] = torch.zeros_like(m.weight)
            deleted_score_dict, remain_score_dict = calc_importance(model, remain_dataset, deleted_dataset, remain_score_dict, deleted_score_dict, join_name)
            # ssd(remain_score_dict, deleted_score_dict, lambd=lambd, alpha=alpha)
            ssd_prune(remain_score_dict, deleted_score_dict, per_ratio, only_deleted=True)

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

def ssd(remain_score_dict, deleted_score_dict, lambd=2, alpha=2):
    for k in deleted_score_dict.keys():
        deleted_score_dict[k] = deleted_score_dict[k] / 500
        remain_score_dict[k] = remain_score_dict[k] /500

        Df = deleted_score_dict[k]    # importance from forget set
        Dr = remain_score_dict[k]     # importance from remain set

        beta = (lambd * Dr) / (Df + 1e-10)  # 缩小比例
        # pd.DataFrame(beta.cpu().numpy()).to_csv(f'{k}_beta.csv', index=False)
        beta = torch.clamp(beta, min=1.0)   # β <= 1

        # mask: where Df > α * Dr
        mask = Df > (alpha * Dr) # 比较比例

        # Apply β scaling only where the mask is true
        k[0].weight.data[mask] *= beta[mask]


def iter_prune(model,remain_dataset, deleted_dataset, ratio):
    @torch.no_grad()
    def linearize(model):
        signs = {}
        for name, param in model.state_dict().items():
            signs[name] = torch.sign(param)
        return signs

    @torch.no_grad()
    def nonlinearize(model, signs):
        for name, param in model.state_dict().items():
            param.mul_(signs[name])

    
    torch.set_grad_enabled(True)
    remain_score_dict, deleted_score_dict = {}, {}
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    iteration_number = 100
    each_ratio = 1 - (1 - ratio) ** (1 / iteration_number)
    remain_dataset_loader = torch.utils.data.DataLoader(remain_dataset, batch_size=100)
    loader = torch.utils.data.DataLoader(deleted_dataset, batch_size=100)
    for idx, (rxb, dxb) in enumerate(zip(remain_dataset_loader, loader)):
        signs = linearize(model)
        rxb = rxb.float().to(train_utils.get_device(), non_blocking=True)
        if hasattr(model, 'update_masks'):
            model.update_masks()
        model.zero_grad()
        rxbhat = model(rxb)
        loss = model.nll(rxbhat, rxb).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        for m in model.modules():
            if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                remain_score_dict[(m, "weight")] = (grad.clone()).pow(2)

        dxb = dxb.float().to(train_utils.get_device(), non_blocking=True)
        if hasattr(model, 'update_masks'):
            model.update_masks()
        model.zero_grad()
        dxbhat = model(dxb)
        loss = model.nll(dxbhat, dxb).mean()
        loss.backward()

        for m in model.modules():
            if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                deleted_score_dict[(m, "weight")] = (grad.clone()).pow(2)

        score_dict = {}
        for k in deleted_score_dict.keys():
            score_dict[k] = deleted_score_dict[k] / remain_score_dict[k]
        nonlinearize(model, signs)
        prune.global_unstructured(
            parameters=score_dict.keys(),
            pruning_method=LargeWeightUnstructured,
            amount=each_ratio,
            importance_scores=score_dict,
        )



        if idx > iteration_number:
            break
    
    