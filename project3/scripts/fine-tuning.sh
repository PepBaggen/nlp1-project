#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=slurm_%x_%j.out

# Eén LoRA-configuratie: trainen op alle 5 folds, daarna voorspellen.
# Gebruik:  sbatch -J <tag> project3/scripts/fine-tuning.sh <tag> [extra fine_tuning.py-argumenten]
# Voorbeeld: sbatch -J r32 project3/scripts/fine-tuning.sh r32 --r 32 --lora_alpha 64

module purge
module load 2025
module load Anaconda3/2025.06-1
source activate nlp1
cd $HOME/nlp1-project/

TAG=$1; shift
DATA="project3/data/cross_validation_sets.pkl"

mkdir -p project3/lora-models project3/predictions/ft

# GPU-geheugen loggen tijdens het trainen
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 2 \
  > project3/lora-models/gpu_${TAG}.csv &
SMI=$!

python3 project3/utils/fine_tuning.py \
  --model_name qwen-0.5b-instruct \
  --input_path $DATA \
  --output_dir project3/lora-models \
  --run_tag $TAG \
  --use_bf16 \
  "$@"

kill $SMI

python3 project3/utils/generate.py \
  --instruction_type 0-shot \
  --model_name qwen-0.5b-instruct-ft-lora \
  --input_path $DATA \
  --adapter_path project3/lora-models/$TAG \
  --output_path project3/predictions/ft \
  --run_tag $TAG

