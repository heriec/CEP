import numpy as np
import torch
from torch import nn
from ar import made


def restructure(model, fcb):
    # ff = np.array([])
    # for i in range(len(fcb)):
    #     ff = np.concatenate((ff, fcb[i]))
    # print(ff, ff.shape)
    # feature = torch.Tensor(ff)
    # true_count = sum(feature)[0]

    # model.net[0] = restructureMaskedLinear(model.net[0], true_count, model.net[0].out_features, feature)
    # model.net[-1] = restructureMaskedLinear(model.net[1], model.net[-1].in_features, true_count, feature)
    # model.direct_io_layer = restructureMaskedLinear(model.direct_io_layer, true_count, true_count, feature)
    for i in range(len(model.embeddings)):
        model.embeddings[i] = restructureEmbedding(model.embeddings[i], torch.tensor(fcb[i], dtype=torch.bool))


def restructureMaskedLinear(layer, in_features, out_features, f):
    print(in_features, out_features)
    new_layer = made.MaskedLinear(in_features, out_features, bias=layer.bias, condition_on_ordering=hasattr(layer, 'condition_on_ordering'))
    if out_features == layer.out_features:
        new_layer.weight.data = layer.weight.data[:, f].clone()
        if layer.bias is not None:
            new_layer.bias.data = layer.bias.data[:, f].clone()
        return new_layer
    elif in_features == layer.in_features:
        new_layer.weight.data = layer.weight.data[f, :].clone()
        if layer.bias is not None:
            new_layer.bias.data = layer.bias.data[f, :].clone()
        return new_layer
    else:
        new_layer.weight.data = layer.weight.data[f, f].clone()
        if layer.bias is not None:
            new_layer.bias.data = layer.bias.data[f, f].clone()
        return new_layer

def restructureEmbedding(layer, f):
    t = f.sum().item()
    if t == layer.weight.data.shape[0]:
        return layer
    new_layer = nn.Embedding(t, layer.embedding_dim, device=layer.weight.device)
    new_layer.weight.data = nn.Parameter(layer.weight.data[f, :].clone(), requires_grad=True)
    return new_layer