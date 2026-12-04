#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=slurm_%x_%j.out

# Voorspellingen op fold 0: originele teksten en DIPPER-parafrases, voor drie aanpakken.
# Draai eerst project3/scripts/paraphrase.sh.
# Gebruik: sbatch -J gen_para project3/scripts/generate-paraphrases.sh [lora-tag, standaard r32]

module purge
module load 2025
module load Anaconda3/2025.06-1
source activate nlp1
cd $HOME/nlp1-project/

TAG=${1:-r32}
ORIG="project3/data/cross_validation_sets.pkl"
PARA="project3/data/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl"
K=4   # few-shot: 4 voorbeelden per emotie, zelfde als in-domain en OOD

for SET in original paraphrased; do
  if [ "$SET" = original ]; then DATA=$ORIG; else DATA=$PARA; fi
  OUT="project3/predictions/paraphrases/$SET"

  # Basismodel 0-shot
  python3 project3/utils/generate.py --fold 0 --instruction_type 0-shot \
    --model_name qwen-0.5b-instruct --input_path $DATA --output_path $OUT

  # Basismodel few-shot (zelfde seed en zelfde ISEAR-training, dus dezelfde voorbeelden voor beide sets)
  python3 project3/utils/generate.py --fold 0 --instruction_type few-shot --num_examples_per_class $K \
    --model_name qwen-0.5b-instruct --input_path $DATA --output_path $OUT

  # LoRA (adapter van fold 0)
  python3 project3/utils/generate.py --fold 0 --instruction_type 0-shot \
    --model_name qwen-0.5b-instruct-ft-lora --input_path $DATA --output_path $OUT \
    --adapter_path project3/lora-models/$TAG --run_tag $TAG
done
