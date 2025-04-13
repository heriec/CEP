import torch
from torch.nn.utils import prune
from ar import made, train_utils


import torch
import torch.nn.utils.prune as prune

class LargeWeightUnstructured(prune.BasePruningMethod):

    PRUNING_TYPE = "unstructured"
    def __init__(self, amount):
        self.amount = amount

    def compute_mask(self, tensor, default_mask):
        importance_scores = tensor
        threshold = torch.quantile(importance_scores, 1 - self.amount)

        mask = torch.where(importance_scores >= threshold, torch.zeros_like(tensor), default_mask)
        return mask
    
def calc_importance(model, deleted_dataset, score_dict):
    torch.set_grad_enabled(True)
    model.train()

    loader = torch.utils.data.DataLoader(deleted_dataset, batch_size=100)
    for idx, xb in enumerate(loader):
        xb = xb.float().to(train_utils.get_device(), non_blocking=True)
        if hasattr(model, 'update_masks'):
            model.update_masks()
        model.zero_grad()
        xbhat = model(xb)
        loss = model.nll(xbhat, xb).mean()
        loss.backward()

        if idx > 500:
            break

        for m in model.modules():
            if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
                grad = m.weight.grad.data if hasattr(m.weight.grad, 'data') else m.weight_orig.grad
                score_dict[(m, "weight")] += (grad.clone()).pow(2)
    model.zero_grad()
    return score_dict


def modify_weight(model, remain_dataset, DELETED_dataset_map, ratio, threshold=0.1):
    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            prune.custom_from_mask(m, name="weight", mask=m.mask)
    score_dict = {}
    for m in model.modules():
        if isinstance(m, made.MaskedLinear) and m != model.direct_io_layer:
            score_dict[(m, "weight")] = torch.zeros_like(m.weight)
    for name, deleted_dataset in DELETED_dataset_map.items():
        print(name)
        score_dict = calc_importance(model, deleted_dataset, score_dict)
    prune.global_unstructured(
            parameters=score_dict.keys(),
            pruning_method=LargeWeightUnstructured,
            amount=ratio,
            importance_scores=score_dict,
        )