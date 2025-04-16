import torch.nn as nn

from ar import made


def get_all_masked_linear_layers(module):
    layers = []
    for child in module.children():
        if isinstance(child, nn.Sequential) or isinstance(child, nn.ModuleList):
            for sub_child in child:
                layers.extend(get_all_masked_linear_layers(sub_child))
        elif isinstance(child, made.MaskedResidualBlock):
            layers.extend(get_all_masked_linear_layers(child.layers))
        elif isinstance(child, made.MaskedLinear):
            layers.append(child)
        else:
            layers.extend(get_all_masked_linear_layers(child))
    return layers

def freeze_module(module):
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_module(module):
    module.train()
    for param in module.parameters():
        param.requires_grad = True


def freeze_schedule(model, epoch, total_epochs, warmup_pct=0.1):
    linear_layers = get_all_masked_linear_layers(model.net)
    print(linear_layers)
    L = len(linear_layers) - 1
    # 前 warmup_pct 不冻结
    warmup_epochs = int(total_epochs * warmup_pct)
    if epoch < warmup_epochs:
        return
    freeze_epochs = total_epochs - warmup_epochs
    freeze_step = (epoch - warmup_epochs) * L // freeze_epochs
    for i in range(freeze_step + 1):
        freeze_module(linear_layers[i])
    print(f"Freezing up to layer {freeze_step} at epoch {epoch}")
