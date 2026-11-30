#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

module purge
module load 2025
module load Anaconda3/2025.06-1
source activate nlp1

cd $HOME/nlp1-project/

MODEL_NAME="qwen-0.5b-instruct"
INPUT_ID_PATH="project3/data/cross_validation_sets.pkl"
OUTPUT_DIR="project3/lora-models"


python3 project3/fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64

