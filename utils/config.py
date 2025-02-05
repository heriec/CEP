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
