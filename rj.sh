srun -J cwhe -p batch -c 6 --gres=gpu:1 --time=72:00:00 --pty /bin/bash
srun -J cwhe -p batch -c 6 --gres=gpu:1 --time=72:00:00 --mem=65536 --pty /bin/bash
srun -J cwhe -p batch -c 6 --gres=gpu:1 --time=72:00:00 --mem=262144 --pty /bin/bash

conda activate neurocard

python run.py --run job-light

python run.py --run job-light --model face

python run_unlearning.py --run job-light --filter imdb-title-range_full-production_year-1999~2010_0.1 --ul-method stale retrain fine-tune negatgrad projected-gradient prune-synflow

python run_unlearning.py --run job-light --filter imdb-title-range_full-production_year-1999~2010_0.5 --ul-method stale retrain fine-tune negatgrad projected-gradient prune-synflow

python run_unlearning.py --run job-light --filter imdb-title-range_full-production_year-1999~2010_0.9 --ul-method stale retrain fine-tune negatgrad projected-gradient prune-synflow

python run_unlearning.py --run job-light --filter imdb-title-range_full-production_year-1999~2010_1 --ul-method stale retrain fine-tune negatgrad projected-gradient prune-synflow ssd

python run_unlearning.py --run job-light --filter multi_table --ul-method stale retrain fine-tune prune-synflow


python run_unlearning.py --run job-light --filter imdb-title-range_full-production_year-1999~2010_1 --eval --ul-method stale retrain fine-tune negatgrad projected-gradient prune-synflow


python -m debugpy --listen 58581 ./debug.py


python run_unlearning.py --run job-light --filter R-1-0.1 R-1-0.3 R-2-0.1 R-2-0.3 --ul-method retrain fine-tune ssd

python run_unlearning.py --run job-light --filter R-2-0.3 --ul-method retrain fine-tune ssd