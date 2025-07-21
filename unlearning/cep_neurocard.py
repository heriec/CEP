import time
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import prune
from ar import made, train_utils

def calc_sensitivity(remain_dataset, join_name):
    remain_dataset.sampler_distribution()
    split = join_name.split('-')
    folder_name = '-'.join([split[0], split[1], split[3]]) if len(split) > 4 else '-'.join([split[0], split[2]])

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
        weights.append(w)

    return weights

def calc_importance(model, sensitivity, deleted_dataset, deleted_score_dict, iter=50):
    torch.set_grad_enabled(True)
    model.train()

    loader = torch.utils.data.DataLoader(deleted_dataset, batch_size=100)
    if not hasattr(deleted_dataset.join_iter_dataset, 'sampler'):
        return deleted_score_dict
    for idx, dxb in enumerate(loader):    
        cur_weights = []
        for i in range(model.nin):
            cur_weights.append(sensitivity[i][dxb[:, i].long()])

        dxb = dxb.float().to(train_utils.get_device(), non_blocking=True)
        if hasattr(model, 'update_masks'):
            model.update_masks()
        model.zero_grad()
        dxbhat = model(dxb)
        loss = model.nll(dxbhat, dxb, weights=cur_weights).mean()
        loss.backward()

        for m in model.modules():
            if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                deleted_score_dict[(m, "weight")] += (grad.clone()).pow(2)


        if idx > iter:
            break
    return deleted_score_dict


def modify_weight(model, remain_dataset, DELETED_dataset_map, join_name, alpha, iter=50):
    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            prune.custom_from_mask(m, name="weight", mask=m.mask)
    
    prune_number = len(DELETED_dataset_map)
    per_alpha = alpha / prune_number
    start = time.time()
    sensitivity_weights = calc_sensitivity(remain_dataset, join_name)
    for name, deleted_dataset in DELETED_dataset_map.items():
        print(name)
        deleted_score_dict = {}
        for m in model.modules():
            if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                deleted_score_dict[(m, "weight")] = torch.zeros_like(m.weight)
        deleted_score_dict = calc_importance(model, sensitivity_weights, deleted_dataset, deleted_score_dict, iter)
        cep_prune(deleted_score_dict, per_alpha)
    print(f'calc importance time: {time.time() - start}')    

def cep_prune(deleted_score_dict, ratio):
    score_dict = {}
    for k in deleted_score_dict.keys():
        score_dict[k] = 1 / deleted_score_dict[k]
    prune.global_unstructured(
            parameters=score_dict.keys(),
            pruning_method=prune.L1Unstructured,
            amount=ratio,
            importance_scores=score_dict,
        )