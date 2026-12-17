#!/bin/bash

################################################################################################
### Slurm configuration. Adjust time, memory, and GPU requests for your cluster if necessary. ###
################################################################################################

#SBATCH --time=0-48:00:00
#SBATCH --job-name=cold_rm_s2
#SBATCH --output=jobs/job-%J.out
#SBATCH --error=jobs/job-%J.err
#SBATCH --gpus=1
#SBATCH --mem=24G

set -euo pipefail

############################
### Experiment variables ###
############################

COLD_TYPE="cold_rm"
MODEL_SETTING="full"
EXCLUDE_MODALITIES=("morgan" "ernie")
IS_SEQ_EMB="False"

# All 15 cold-start jobs append to this result table when run sequentially.
RESULT_NAME="cold_5seed_reproduction"
IS_PLOT="False"
PLOT_NAME="reproduction_cold_rm_seed2"
LOG_NAME="cold-rm_reproduction_seed2"

# joint cold RNA-molecule early stopping: patience / warm-up epochs / minimum improvement.
PATIENCE=20
WARM_UP_EPOCHS=50
DELTA=1e-6

# Prepared cold-start folds are fixed, so no dataset seed is required.
SEED=2

EXP_NAME="multistructrsa_cold_rm_seed2"
LOG_MSG="MultiStructRSA joint cold RNA-molecule evaluation; seed=${SEED}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../_reproduction_runner.bash"
run_cold_experiment
