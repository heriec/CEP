import argparse
import os
import ray
import torch
from ray import tune

from ar import NeuroCard
from nf.face import Face
from utils import load_dataset_config, single_addition_config
from utils.config import load_model_config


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
    
    parser.add_argument('--model',
                    default='neurocard',
                    type=str,
                    help='Model to use for training.')

    args = parser.parse_args()
    ray.init(ignore_reinit_error=True)

    num_gpus = args.gpus if torch.cuda.is_available() else 0
    num_cpus = args.cpus

    tune_config = {
        'run': NeuroCard if args.model == 'neurocard' else Face,
        'checkpoint_at_end': True,
        'checkpoint_freq': 1,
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
                'cwd': os.getcwd(),
                **load_dataset_config(experiment_name),
                **load_model_config(args.model),
                **single_addition_config(experiment_name, num_gpus, num_cpus)
            },
        }
    tune.run_experiments(experiments, concurrent=True)
