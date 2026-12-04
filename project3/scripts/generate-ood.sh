#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=slurm_%x_%j.out

# OOD-evaluatie op enISEAR (maak de pickles eerst met project3/utils/make_ood_enisear.py).
# Gebruik: sbatch -J ood_<naam> project3/scripts/generate-ood.sh <ood_enisear|ood_enisear_clean> <lora-tag>
# Voorbeeld: sbatch -J ood_raw project3/scripts/generate-ood.sh ood_enisear baseline

module purge
module load 2025
module load Anaconda3/2025.06-1
source activate nlp1
cd $HOME/nlp1-project/

DATASET=$1          # ood_enisear of ood_enisear_clean
TAG=${2:-baseline}  # welke LoRA-configuratie uit project3/lora-models
DATA="project3/data/${DATASET}.pkl"
OUT="project3/predictions/${DATASET}"

# Basismodel 0-shot: greedy en voor elke fold dezelfde testset, dus 1 fold is genoeg
python3 project3/utils/generate.py --fold 0 --instruction_type 0-shot \
  --model_name qwen-0.5b-instruct --input_path $DATA --output_path $OUT

# Basismodel few-shot: per fold andere voorbeelden (uit ISEAR-training), dus alle 5 folds
python3 project3/utils/generate.py --instruction_type few-shot --num_examples_per_class 4 \
  --model_name qwen-0.5b-instruct --input_path $DATA --output_path $OUT

# LoRA: per fold een eigen adapter, dus alle 5 folds
python3 project3/utils/generate.py --instruction_type 0-shot \
  --model_name qwen-0.5b-instruct-ft-lora --input_path $DATA --output_path $OUT \
  --adapter_path project3/lora-models/$TAG --run_tag $TAG
