#!/bin/bash

################################################################################################
### Slurm configuration. Adjust time, memory, and GPU requests for your cluster if necessary. ###
################################################################################################

#SBATCH --time=0-48:00:00
#SBATCH --job-name=cv_5fold_s1
#SBATCH --output=jobs/job-%J.out
#SBATCH --error=jobs/job-%J.err
#SBATCH --gpus=1
#SBATCH --mem=24G

set -euo pipefail

############################
### Experiment variables ###
############################

MODEL_SETTING="full"
EXCLUDE_MODALITIES=("morgan" "ernie")
IS_SEQ_EMB="False"

RESULT_NAME="stratified_5fold_reproduction"
SAVE_PREDICTIONS="True"
IS_PLOT="False"
PLOT_NAME="reproduction_cv_seed1"
LOG_NAME="cv_reproduction_seed1"

# Early stopping: patience / warm-up epochs / minimum improvement.
PATIENCE=20
WARM_UP_EPOCHS=50
DELTA=1e-6

SEED=1
DATASET_SEED=2

EXP_NAME="multistructrsa_stratified_5fold_seed1"
LOG_MSG="MultiStructRSA stratified 5-fold CV; seed=${SEED}; dataset_seed=${DATASET_SEED}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../_reproduction_runner.bash"
run_cv_experiment
