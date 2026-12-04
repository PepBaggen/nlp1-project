#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=slurm_%x_%j.out

# Parafraseert 100 teksten per emotie (700 in totaal) uit de validatie van fold 0 met DIPPER (T5-XXL, 11B).
# Gebruik: sbatch -J paraphrase project3/scripts/paraphrase.sh

module purge
module load 2025
module load Anaconda3/2025.06-1
source activate nlp1
cd $HOME/nlp1-project/

python3 -c "import nltk; nltk.download('punkt_tab', quiet=True)"

python3 project3/utils/paraphrase.py \
  --fold 0 \
  --input_path project3/data/cross_validation_sets.pkl \
  --output_path project3/data/paraphrases \
  --num_samples_per_class 100 \
  --lex_diversity 40 \
  --order_diversity 20
