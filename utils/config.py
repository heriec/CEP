import os
import json

CONFIG_DIR = 'config'


def load_config(json_file, raw_config={}):
    json_file = json_file + '.json'
    json_file = os.path.join(CONFIG_DIR, json_file)
    if os.path.exists(json_file):
        with open(json_file, 'r', encoding='utf-8') as file:
            file_config = json.load(file)
            raw_config.update(file_config)
    else:
        Exception(f'Warning: {json_file} not found.')
    return raw_config


def single_addition_config(experiment_name, num_gpus, num_cpus):
    return {
        '__run': experiment_name,
        '__gpu': num_gpus,
        '__cpu': num_cpus
    }


def load_dataset_config(experiment_name):
    assert experiment_name in ['job-light', 'job-light-ranges', 'job-m-large']
    config = load_config('base')
    config = load_config(experiment_name, config)
    return config

def load_model_config(model):
    assert model in ['neurocard', 'face']
    return load_config(f'model/{model}', {})

def load_unlearning_config(method, model, config):
    assert method in ['stale', 'retrain', 'negatgrad',
                      'fine-tune', 'projected-gradient', 'prune-synflow', 'ssd', 'freeze']
    return load_config(f'unlearning/{model}/{method}', config)


def load_filter_config(filter):
    return load_config(f'filter/{filter}', {})


def load_eval_config(method, model, config):
    return load_config(f'eval/{model}/{method}', config)
