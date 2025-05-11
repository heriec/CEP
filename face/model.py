import os
import nflows as nf
from nflows import distributions
from nflows import utils
from nflows import flows

import torch
import torch.nn.functional as F


def create_linear_transform(linear_transform_type, features):
    if linear_transform_type == 'permutation':
        return nf.transforms.RandomPermutation(features=features)
    elif linear_transform_type == 'lu':
        return nf.transforms.CompositeTransform([
            nf.transforms.RandomPermutation(features=features),
            nf.transforms.LULinear(features, identity_init=True)
        ])
    elif linear_transform_type == 'svd':
        return nf.transforms.CompositeTransform([
            nf.transforms.RandomPermutation(features=features),
            nf.transforms.SVDLinear(
                features, num_householder=10, identity_init=True)
        ])
    else:
        raise ValueError


def create_base_transform(i, features, hidden_features, num_transform_blocks, dropout_probability, use_batch_norm, num_bins, tail_bound):
    mask = nf.utils.create_alternating_binary_mask(features, even=(i % 2 == 0))
    return nf.transforms.coupling.PiecewiseRationalQuadraticCouplingTransform(
        mask=mask,
        transform_net_create_fn=lambda in_features, out_features: nf.nn.nets.ResidualNet(
            in_features=in_features,
            out_features=out_features,
            hidden_features=hidden_features,
            context_features=None,
            num_blocks=num_transform_blocks,
            activation=F.relu,
            dropout_probability=dropout_probability,
            use_batch_norm=use_batch_norm
        ),
        num_bins=num_bins,
        tails='linear',
        tail_bound=tail_bound,
        apply_unconditional_transform=True
    )


# torch.masked_select()
def create_transform(num_flow_steps, linear_transform_type, features, hidden_features, num_transform_blocks, dropout_probability, use_batch_norm, num_bins, tail_bound):
    transform = nf.transforms.CompositeTransform([
        nf.transforms.CompositeTransform([
            create_linear_transform(linear_transform_type, features),
            create_base_transform(i, features, hidden_features, num_transform_blocks,
                                  dropout_probability, use_batch_norm, num_bins, tail_bound)
        ]) for i in range(num_flow_steps)
    ] + [
        create_linear_transform(linear_transform_type, features)
    ])
    return transform


def load_reained_model(dataset_name, num_flow_steps, linear_transform_type, features, hidden_features, num_transform_blocks, dropout_probability, use_batch_norm, num_bins, tail_bound, flow_id=None):
    distribution = distributions.StandardNormal((features,))
    transform = create_transform(num_flow_steps, linear_transform_type, features, hidden_features, num_transform_blocks, dropout_probability, use_batch_norm, num_bins, tail_bound)
    flow = flows.Flow(transform, distribution)

    if flow_id is None:
        return flow

    path = os.path.join('./train/models/{}'.format(dataset_name),
                        '{}-id{}-best-val.t'.format(dataset_name, flow_id))

    flow.load_state_dict(torch.load(path))

    n_params = utils.get_num_parameters(flow)
    print('There are {} trainable parameters in this model.'.format(n_params))
    print('Parameters total size is {} MB'.format(n_params * 4 / 1024 / 1024))
    return flow