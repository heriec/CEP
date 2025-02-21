srun -J cwhe -p batch -c 6 --gres=gpu:1 --time=72:00:00 --pty /bin/bash

srun -J cwhe -p batch -c 6 --gres=gpu:1 --time=72:00:00 --mem=262144 --pty /bin/bash

conda activate neurocard

python run.py --run job-light
python run_unlearning.py --run job-light --filter filter/imdb-title-range_full-production_year-1999~2010_0.1 --ul-method baseline
python run_unlearning.py --run job-light --filter filter/imdb-title-range_full-production_year-1999~2010_0.1 --ul-method retain
python run_unlearning.py --run job-light --filter filter/imdb-title-range_full-production_year-1999~2010_0.1 --ul-method fine-tune
python run_unlearning.py --run job-light --filter filter/imdb-title-range_full-production_year-1999~2010_0.1 --ul-method negatgrad
python run_unlearning.py --run job-light --filter filter/imdb-title-range_full-production_year-1999~2010_0.1 --ul-method projected-gradient
python run_unlearning.py --run job-light --filter filter/imdb-title-range_full-production_year-1999~2010_1 --ul-method prune-synflow