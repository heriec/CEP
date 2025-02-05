import argparse
import ray
import torch
from ray import tune

import experiments
from ar import NeuroCard
from utils import load_config
from utils.config import single_addition_config


def single_run_config(experiment_name):
    assert experiment_name in ['job-light', 'job-light-ranges']
    config = load_config('base')
    config = load_config(experiment_name, config)
    return config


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

    args = parser.parse_args()
    ray.init(ignore_reinit_error=True)

    num_gpus = args.gpus if torch.cuda.is_available() else 0
    num_cpus = args.cpus

    tune_config = {
        'run': NeuroCard,
        'checkpoint_at_end': True,
        'resources_per_trial': {
            'gpu': num_gpus,
            'cpu': num_cpus,
        },
    }
    experiments = {}
    for experiment_name in args.run:
        experiments[experiment_name] = {
            **tune_config,
            'config': {
                **single_run_config(experiment_name),
                **single_addition_config(experiment_name, num_gpus, num_cpus)
            },
        }
    tune.run_experiments(experiments, concurrent=True)
