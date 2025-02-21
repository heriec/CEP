import torch
from torch.nn import Conv2d

from ar import train_utils


def check_sparsity(model):
    sum_list = 0
    zero_sum = 0

    for name, m in model.named_modules():
        if isinstance(m, Conv2d):
            sum_list = sum_list + float(m.weight.nelement())
            zero_sum = zero_sum + float(torch.sum(m.weight == 0))

    if zero_sum:
        remain_weight_ratie = 100 * (1 - zero_sum / sum_list)
        print("* remain weight ratio = ", 100 * (1 - zero_sum / sum_list), "%")
    else:
        print("no weight for calculating sparsity")
        remain_weight_ratie = None

    return remain_weight_ratie


def synflow_prune(model, dataloader, ratio):
    iteration_number = (
        100  # In SynFlow Paper, an iteration number of 100 performs well
    )
    each_ratio = 1 - (1 - ratio) ** (1 / iteration_number)
    for _ in range(iteration_number):
        score_dict = synflow_importance_score(model, dataloader)
    print("prune ok")

def synflow_importance_score(
    model,
    dataloader,
):
    @torch.no_grad()
    def linearize(model):
        signs = {}
        for name, param in model.state_dict().items():
            signs[name] = torch.sign(param)
            param.abs_()
        return signs

    @torch.no_grad()
    def nonlinearize(model, signs):
        # model.float()
        for name, param in model.state_dict().items():
            param.mul_(signs[name])
    torch.set_grad_enabled(True)
    model.eval()  # Crucial! BatchNorm will break the conservation laws for synaptic saliency
    model.zero_grad()
    score_dict = {}
    signs = linearize(model)

    loader = torch.utils.data.DataLoader(dataloader, batch_size=100)
    num_orders_to_forward = len(model.orderings)
    xb = next(iter(loader))
    if isinstance(xb, list):
        # This happens if using data.TensorDataset.
        assert len(xb) == 1, xb
        xb = xb[0]
    xb = xb.float().to(train_utils.get_device(), non_blocking=True)
    xbhat = None
    model_logits = []
    for i in range(num_orders_to_forward):
        if hasattr(model, 'update_masks'):
            # We want to update_masks even for first ever batch.
            model.update_masks()

        model_out = model(xb)
        model_logits.append(model_out)
        if xbhat is None:
            xbhat = torch.zeros_like(model_out)
        xbhat += model_out
    xbhat += model_out
    
    logps = []  # [batch size, num orders]
    assert len(model_logits) == num_orders_to_forward, len(
        model_logits)
    for logits in model_logits:
        # Note the minus.
        logps.append(
            -model.nll(logits, xb))
    logps = torch.stack(logps, dim=1)
    logps = logps.logsumexp(dim=1) + torch.log(
        torch.tensor(1.0 / num_orders_to_forward, device=logps.device))
    loss = (-logps).mean()
    loss.detach()
    loss.backward()

    for m in model.modules():
        if isinstance(m, (Conv2d,)):
            if hasattr(m, "weight_orig"):
                score_dict[(m, "weight")] = (
                    m.weight_orig.grad.data * m.weight.data
                ).abs()
            else:

                score_dict[(m, "weight")] = (
                    m.weight.grad.data * m.weight.data).abs()
    model.zero_grad()
    nonlinearize(model, signs)
    return score_dict
