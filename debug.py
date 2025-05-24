

import os
from ar.neurocard import NeuroCard
from nf.face import Face
from unlearning.face_unlearning import FaceUnlearning
from unlearning.neurocard_unlearning import NeuroCardUnlearning
from utils.config import load_config, load_dataset_config, load_eval_config, load_model_config, load_unlearning_config


if __name__ == '__main__':
    config = load_dataset_config('job-light')
    config['cwd'] = os.getcwd()
    config['filters'] = load_config('filter/imdb-title-range_full-production_year-1999~2010_1', {})
    model_config = load_model_config('face')
    config.update(model_config)
    config = load_unlearning_config('retrain', 'face', config)
    # config['eval'] = True
    config['__gpu'] = 1
    config['__cpu'] = 6
    config['__run'] = 'debug'
    config['lr_scheduler'] = "OneCycleLR-0.28"
    config['label_smoothing'] = 0
    config['resmade_drop_prob'] = 0.1
    config['max_steps'] = 500
    config['word_size_bits'] = 11
    # unlearning = NeuroCard(config)
    # unlearning = NeuroCardUnlearning(config)
    # unlearning = Face(config)
    unlearning = FaceUnlearning(config)
    unlearning.step()
