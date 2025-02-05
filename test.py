import json

from experiments import *
from utils import load_config

def find_extra_keys(base_dict, extended_dict):
    extra = {}
    for key, value in extended_dict.items():
        if key not in base_dict:
            extra[key] = value
        elif isinstance(value, dict) and isinstance(base_dict.get(key), dict):
            nested_extra = find_extra_keys(base_dict[key], value)
            if nested_extra:
                extra[key] = nested_extra
        elif isinstance(value, list) and isinstance(base_dict.get(key), list):
            if len(value) != len(base_dict[key]):
                extra[key] = value
            else:
                is_eq = True
                for i in range(len(value)):
                    if value[i] != base_dict[key][i]:
                        is_eq = False
                        break
                if not is_eq:
                    extra[key] = value
        else:
            if value != base_dict[key]:
                extra[key] = value
    return extra



if __name__ == '__main__':
    # json.dump(BASE_CONFIG, open('config/base.json', 'w'), indent=4)
    # json.dump(JOB_LIGHT_BASE, open('config/job-light-base.json', 'w'), indent=4)
    # json.dump(EXPERIMENT_CONFIGS['job-light'], open('config/job-light.json', 'w'), indent=4)
    # json.dump(EXPERIMENT_CONFIGS['job-light-ranges'], open('config/job-light-ranges.json', 'w'), indent=4)
    for k, v in EXPERIMENT_CONFIGS.items():
        json.dump(v, open(f'config/{k}.json', 'w'), indent=4)
        differences = find_extra_keys(BASE_CONFIG, v)
        json.dump(differences, open(f'config/{k}.json', 'w'), indent=4)