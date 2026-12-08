#!/bin/bash
# Dient de LoRA-sweep in: één Slurm-job per configuratie (elk alle 5 folds).
# Draaien op de login-node met:  bash project3/scripts/submit_sweep.sh   (dus NIET met sbatch)
#
# Baseline: r=8, alpha=16, lr=2e-4, 1 epoch, attention-modules (q,k,v,o), batch 64, seed 0.
# Elke andere run verandert precies één ding ten opzichte van de baseline.

cd $HOME/nlp1-project/

# sbatch -J baseline project3/scripts/fine-tuning.sh baseline
# sbatch -J r2       project3/scripts/fine-tuning.sh r2     --r 2  --lora_alpha 4
# sbatch -J r32      project3/scripts/fine-tuning.sh r32    --r 32 --lora_alpha 64
# sbatch -J lr5e-5   project3/scripts/fine-tuning.sh lr5e-5 --learning_rate 5e-5

sbatch -J r64      project3/scripts/fine-tuning.sh r64    --r 64  --lora_alpha 128
sbatch -J r128     project3/scripts/fine-tuning.sh r128   --r 128 --lora_alpha 256
