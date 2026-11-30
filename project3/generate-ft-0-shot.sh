#!/bin/bash
#SBATCH --time=01:00:00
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

INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct-ft-lora"
INPUT_ID_PATH="project3/data/cross_validation_sets.pkl"
OUTPUT_ID_PATH="project3/predictions"


python3 project3/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}" \
  --adapter_path "project3/lora-models"

