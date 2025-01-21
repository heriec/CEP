#!/bin/bash 
#SBATCH -J cwhe
#SBATCH -N 1 
#SBATCH --ntasks-per-node=6
#SBATCH --time=72:00:00
conda activate neurocard
python run.py --run job-light