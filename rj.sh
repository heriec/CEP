srun -J cwhe -p batch -c 6 --gres=gpu:1 --time=72:00:00 --pty /bin/bash

srun -J cwhe -p batch -c 6 --gres=gpu:1 --time=72:00:00 --mem=262144 --pty /bin/bash

conda activate neurocard

python run.py --run job-light

python run_unlearning.py --run job-light --filter filter/imdb-cast_info-range_full-id-1~100000