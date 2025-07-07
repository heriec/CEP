"""Tune-integrated training script for parallel experiments."""

import argparse
import copy
import os
import ray
from ray import tune
import torch
from unlearning.face_unlearning import FaceUnlearning
from unlearning.neurocard_unlearning import NeuroCardUnlearning
from utils import *
from utils.config import load_eval_config, load_filter_config, load_model_config

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--run',
                        nargs='+',
                        default='job-light',
                        type=str,
                        required=False,
                        help='List of experiments to run.')
    parser.add_argument('--eval',
                        action='store_true',
                        help='Whether to evaluate the model.')
    parser.add_argument('--model',
                        nargs='+',
                        default='neurocard',
                        type=str,
                        help='Model to use for training.')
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
                        nargs='+',
                        type=str,
                        required=False,
                        help='unlearning args')

    parser.add_argument('--filter',
                        nargs='+',
                        type=str,
                        required=False,
                        help='unlearning args')

    args = parser.parse_args()
    ray.init(ignore_reinit_error=True)

    num_gpus = args.gpus if torch.cuda.is_available() else 0
    num_cpus = args.cpus
    experiments = {}
    for experiment_name in args.run:
        config = load_dataset_config(experiment_name)
        config['cwd'] = os.getcwd()
        models = args.model if isinstance(args.model, list) else [args.model]
        for model in models:
            for filter in args.filter:
                config['filters'] = load_filter_config(filter)
                for method in args.ul_method:
                    cur_config = copy.deepcopy(config)
                    name = f'{method}-{filter}-{experiment_name}-{model}'
                    mode = 'online' if True else 'offline'
                    project = f'{experiment_name}-{model}'
                    eval_config = load_eval_config(method, model, {}) if args.eval else {}
                    experiments[name] = {
                        'run': NeuroCardUnlearning if model == 'neurocard' else FaceUnlearning,
                        'checkpoint_at_end': True,
                        'checkpoint_freq': 1,
                        'resources_per_trial': {
                            'gpu': num_gpus,
                            'cpu': num_cpus,
                        },
                        'config': {
                            'name': name,
                            'project': project,
                            'mode': mode,
                            **cur_config,
                            **load_model_config(model),
                            **load_unlearning_config(method, model, {}),
                            **eval_config,
                            **single_addition_config(name, num_gpus, num_cpus)
                        },
                    }

    tune.run_experiments(experiments, concurrent=True)
