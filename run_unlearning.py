"""Tune-integrated training script for parallel experiments."""

import argparse
import collections
import glob
from itertools import cycle
import os
import pprint
import time

import numpy as np
import pandas as pd
import ray
from ray import tune
from ray.tune import logger as tune_logger
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

import common
import datasets
import estimators as estimators_lib
import experiments
import factorized_sampler
import fair_sampler
import join_utils
import made
import train_utils
import transformer
from unlearning.dataset import filterDataset
from unlearning.filter import get_filter_Spec
from neurocard_unlearning import NeuroCardUnlearning

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--run',
                        nargs='+',
                        default=experiments.TEST_CONFIGS.keys(),
                        type=str,
                        required=False,
                        help='List of experiments to run.')
    # Resources per trial.
    parser.add_argument('--cpus',
                        default=1,
                        type=int,
                        required=False,
                        help='Number of CPU cores per trial.')
    parser.add_argument(
        '--gpus',
        default=1,
        type=int,
        required=False,
        help='Number of GPUs per trial. No effect if no GPUs are available.')

    parser.add_argument('--filter',
                        default='single',
                        type=str,
                        required=False,
                        help='unlearning args')
    
    args = parser.parse_args()
    ray.init(ignore_reinit_error=True)

    for k in args.run:
        assert k in experiments.EXPERIMENT_CONFIGS, 'Available: {}'.format(
            list(experiments.EXPERIMENT_CONFIGS.keys()))

    num_gpus = args.gpus if torch.cuda.is_available() else 0
    num_cpus = args.cpus

    E = [
        {
            'run': NeuroCardUnlearning,
            'checkpoint_at_end': True,
            'resources_per_trial': {
                'gpu': num_gpus,
                'cpu': num_cpus,
            },
            'config': dict(
                experiments.EXPERIMENT_CONFIGS[k], **{
                    '__run': k,
                    '__gpu': num_gpus,
                    '__cpu': num_cpus,
                }),
        } for k in args.run
    ]
    experiments = {}
    for e in E:
        per = get_filter_Spec(args.filter, e)
        experiments.update(per)

    tune.run_experiments(experiments, concurrent=True)
