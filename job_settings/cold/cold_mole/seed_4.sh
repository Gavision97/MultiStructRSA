#!/bin/bash

################################################################################################
### Slurm configuration. Adjust time, memory, and GPU requests for your cluster if necessary. ###
################################################################################################

#SBATCH --time=0-48:00:00
#SBATCH --job-name=cold_mole_s4
#SBATCH --output=jobs/job-%J.out
#SBATCH --error=jobs/job-%J.err
#SBATCH --gpus=1
#SBATCH --mem=24G

set -euo pipefail

############################
### Experiment variables ###
############################

COLD_TYPE="cold_mole"
MODEL_SETTING="full"
EXCLUDE_MODALITIES=("morgan" "ernie")
IS_SEQ_EMB="False"

# All 15 cold-start jobs append to this result table when run sequentially.
RESULT_NAME="cold_5seed_reproduction"
IS_PLOT="False"
PLOT_NAME="reproduction_cold_mole_seed4"
LOG_NAME="cold-mole_reproduction_seed4"

# cold molecule early stopping: patience / warm-up epochs / minimum improvement.
PATIENCE=15
WARM_UP_EPOCHS=10
DELTA=1e-3

# Prepared cold-start folds are fixed, so no dataset seed is required.
SEED=4

EXP_NAME="multistructrsa_cold_mole_seed4"
LOG_MSG="MultiStructRSA cold molecule evaluation; seed=${SEED}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../_reproduction_runner.bash"
run_cold_experiment
