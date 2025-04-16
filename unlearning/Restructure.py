import collections
import numpy as np
import pandas as pd
import torch
from torch import nn
from ar import made
from ar.sampler import factorized_sampler


def restructure(model, retain_dataset, table_cols_domains, sampler_batch_size=4096, factorize=True):
    # ff = np.array([])
    # for i in range(len(fcb)):
    #     ff = np.concatenate((ff, fcb[i]))
    # print(ff, ff.shape)
    # feature = torch.Tensor(ff)
    # true_count = sum(feature)[0]

    # model.net[0] = restructureMaskedLinear(model.net[0], true_count, model.net[0].out_features, feature)
    # model.net[-1] = restructureMaskedLinear(model.net[1], model.net[-1].in_features, true_count, feature)
    # model.direct_io_layer = restructureMaskedLinear(model.direct_io_layer, true_count, true_count, feature)
    
    # change retain dataset
    retain_dataset, fcb = restructureDataset(retain_dataset, table_cols_domains, sampler_batch_size, factorize)
    # change input_bins
    model.input_bins = [f.sum().item() for f in fcb]
    for i in range(len(model.embeddings)):
        model.embeddings[i] = restructureEmbedding(model.embeddings[i], torch.tensor(fcb[i], dtype=torch.bool))
    return retain_dataset
    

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
    print(layer.weight.data.shape, "is updated to", new_layer.weight.data.shape)
    return new_layer

def restructureDataset(join_iter_dataset, table_cols_domains, sampler_batch_size, factorize=True):
    fcbs = []
    jid = join_iter_dataset.join_iter_dataset if factorize else join_iter_dataset
    fact_idx = 0
    for i, (ft_columns, ft_columns_type) in enumerate(zip(jid.combined_columns, jid.combined_columns_types)):
        if factorize and ft_columns in join_iter_dataset.fact_col_mapping:
            for fact_col in join_iter_dataset.fact_col_mapping[ft_columns]:
                fcbs.append(np.ones(fact_col.distribution_size, dtype=bool))
                # TODO : 这里需要处理fact_col的分布 暂时不知道如何处理
                fact_idx += 1
        elif ft_columns.name.startswith('__'):
            fcbs.append(np.ones(ft_columns.distribution_size, dtype=bool))
            fact_idx += 1
        else:
            c_name, remain_vs, full_vs = table_cols_domains[i]
            remain_vs = insertNan(remain_vs)
            jid.combined_columns[i].InjectDistribution(remain_vs)
            fcb = np.isin(full_vs, remain_vs)
            fcb[0] = True
            # 还需要处理join_iter_dataset.columns的列
            if factorize:
                join_iter_dataset.columns[fact_idx].InjectDistribution(remain_vs)
            fcbs.append(fcb)
            fact_idx += 1

    jid.buffer = None
    jid.pointer = sampler_batch_size
    return join_iter_dataset, fcbs
            
def insertNan(vs):
    if not pd.isnull(vs[0]):
        if vs.dtype == np.dtype('object'):
            vs = np.insert(vs, 0, np.nan)
        else:
            vs = np.insert(vs.astype(np.float64, copy=False), 0, np.nan)
    return vs