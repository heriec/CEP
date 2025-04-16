

def freeze_module(module):
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_module(module):
    module.train()
    for param in module.parameters():
        param.requires_grad = True

def freeze_up_to_layer(model, freeze_index):
    layers = list(model.net)
    for i in range(freeze_index + 1):  # inclusive
        print(layers[i])
        for param in layers[i].parameters():
            param.requires_grad = False
        layers[i].eval()


def freeze_schedule(model, epoch, total_epochs, warmup_pct=0.1):
    layers = list(model.net)
    L = len(layers)
    # 前 warmup_pct 不冻结
    warmup_epochs = int(total_epochs * warmup_pct)
    if epoch < warmup_epochs:
        return
    freeze_epochs = total_epochs - warmup_epochs
    freeze_step = (epoch - warmup_epochs) * L // freeze_epochs
    freeze_up_to_layer(model, freeze_step)
    print(f"Freezing up to layer {freeze_step} at epoch {epoch}")
