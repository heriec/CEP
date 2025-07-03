

import os
from ar.neurocard import NeuroCard
from nf.face import Face
from unlearning.face_unlearning import FaceUnlearning
from unlearning.neurocard_unlearning import NeuroCardUnlearning
from utils.config import load_config, load_dataset_config, load_eval_config, load_model_config, load_unlearning_config


if __name__ == '__main__':
    workload = 'job-light'
    model = 'face'
    method = 'ssd'
    filter = 'filter/imdb-A6-1-0.5'

    config = load_dataset_config(workload)
    config['cwd'] = os.getcwd()
    config['filters'] = load_config(filter, {})
    model_config = load_model_config(model)
    config.update(model_config)
    config = load_unlearning_config(method, model, config)
    # config['eval'] = True
    config["name"] = 'debug'
    config['project'] = 'debug'
    config['mode'] = 'offline'
    
    config["epochs_per_iteration"] = 1
    config['__gpu'] = 1
    config['__cpu'] = 6
    config['__run'] = 'debug'
    config['lr_scheduler'] = "OneCycleLR-0.28"
    config['label_smoothing'] = 0
    config['resmade_drop_prob'] = 0.1
    config['max_steps'] = 50
    config['word_size_bits'] = 11
    # unlearning = NeuroCard(config)
    # unlearning = NeuroCardUnlearning(config)
    # unlearning = Face(config)
    unlearning = FaceUnlearning(config)
    unlearning.step()
