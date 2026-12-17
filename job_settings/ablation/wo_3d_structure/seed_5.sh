#!/bin/bash

################################################################################################
### Slurm configuration. Adjust time, memory, and GPU requests for your cluster if necessary. ###
################################################################################################

#SBATCH --time=0-48:00:00
#SBATCH --job-name=abl_wo_3d_s5
#SBATCH --output=jobs/job-%J.out
#SBATCH --error=jobs/job-%J.err
#SBATCH --gpus=1
#SBATCH --mem=24G

set -euo pipefail

############################
### Experiment variables ###
############################

MODEL_SETTING="w/o 3D struct"
EXCLUDE_MODALITIES=("morgan" "ernie")
IS_SEQ_EMB="True"

# All 20 ablation jobs append to this result table when run sequentially.
RESULT_NAME="ablation_5seed_reproduction"
SAVE_PREDICTIONS="False"
IS_PLOT="False"
PLOT_NAME="reproduction_ablation_wo_3d_structure_seed5"
LOG_NAME="ablation-wo-3d-structure_reproduction_seed5"

# Stratified CV early stopping: patience / warm-up epochs / minimum improvement.
PATIENCE=20
WARM_UP_EPOCHS=50
DELTA=1e-6

SEED=5
DATASET_SEED=2

EXP_NAME="multistructrsa_ablation_wo_3d_structure_seed5"
LOG_MSG="MultiStructRSA ablation (without 3D structure); seed=${SEED}; dataset_seed=${DATASET_SEED}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../_reproduction_runner.bash"
run_cv_experiment
