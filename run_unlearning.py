"""Tune-integrated training script for parallel experiments."""

import argparse
import os
import ray
from ray import tune
import torch
from unlearning.filter import get_filter_Spec
from unlearning.neurocard_unlearning import NeuroCardUnlearning
from utils import *

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--run',
                        nargs='+',
                        default='job-light',
                        type=str,
                        required=False,
                        help='List of experiments to run.')
    # Resources per trial.
    parser.add_argument('--cpus',
                        default=6,
                        type=int,
                        required=False,
                        help='Number of CPU cores per trial.')
    parser.add_argument(
        '--gpus',
        default=1,
        type=int,
        required=False,
        help='Number of GPUs per trial. No effect if no GPUs are available.')

    parser.add_argument('--ul-method',
                        default='negatgrad',
                        type=str,
                        required=False,
                        help='unlearning args')

    parser.add_argument('--filter',
                        type=str,
                        required=False,
                        help='unlearning args')

    args = parser.parse_args()
    ray.init(ignore_reinit_error=True)

    num_gpus = args.gpus if torch.cuda.is_available() else 0
    num_cpus = args.cpus

    tune_config = {
        'run': NeuroCardUnlearning,
        'checkpoint_at_end': True,
        'resources_per_trial': {
            'gpu': num_gpus,
            'cpu': num_cpus,
        },
    }
    experiments = {}
    for experiment_name in args.run:
        dataset_config = load_dataset_config(experiment_name)
        dataset_config = load_unlearning_config(args.ul_method, dataset_config)
        dataset_config['filters'] = load_config(args.filter, {})
        dataset_config['cwd'] = os.getcwd()

        experiments[experiment_name] = {
            **tune_config,
            'config': {
                **dataset_config,
                **single_addition_config(experiment_name, num_gpus, num_cpus)
            },
        }

    tune.run_experiments(experiments, concurrent=True)
