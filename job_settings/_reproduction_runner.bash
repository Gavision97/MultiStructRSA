# Shared command builders for the reproducibility Slurm jobs.
# This file is sourced by the scripts below job_settings/{cv,cold,ablation}.

_require_variables() {
  local name
  for name in "$@"; do
    if [[ -z "${!name+x}" ]]; then
      echo "Missing required experiment variable: $name" >&2
      return 2
    fi
  done
}

_prepare_project() {
  local runner_dir
  runner_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PROJECT_DIR="$(cd "$runner_dir/.." && pwd)"
  cd "$PROJECT_DIR"

  export PYTHONPATH="${PYTHONPATH:-}:$PROJECT_DIR"
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
}

run_cv_experiment() {
  _require_variables \
    EXP_NAME MODEL_SETTING EXCLUDE_MODALITIES IS_SEQ_EMB \
    RESULT_NAME SAVE_PREDICTIONS \
    IS_PLOT PLOT_NAME LOG_NAME LOG_MSG PATIENCE WARM_UP_EPOCHS DELTA \
    SEED DATASET_SEED
  _prepare_project

  python main.py \
    --setting cv \
    --cv_method all \
    --k_fold 5 \
    --exp_name "$EXP_NAME" \
    --res_file_name "$RESULT_NAME" \
    --save_predictions "$SAVE_PREDICTIONS" \
    --save_model False \
    --log_file_name "$LOG_NAME" \
    --log_msg "$LOG_MSG" \
    --is_plot "$IS_PLOT" \
    --plot_name "$PLOT_NAME" \
    --model_setting "$MODEL_SETTING" \
    --exclude_modalities "${EXCLUDE_MODALITIES[@]}" \
    --train_setting 4 \
    --val_setting 4 \
    --is_seq_emb "$IS_SEQ_EMB" \
    --lr 2e-5 \
    --wd 1e-6 \
    --dropout 0.1 \
    --patience "$PATIENCE" \
    --warm_up_epochs "$WARM_UP_EPOCHS" \
    --delta "$DELTA" \
    --d_model 128 \
    --ffn_mult 4 \
    --bdcf_blocks 2 \
    --node_pool mean \
    --token_pool mean \
    --smiles_seq_setting deep \
    --smiles_expert_setting proj \
    --freeze_grnade False \
    --batch_size 1 \
    --num_workers 0 \
    --device cuda \
    --seed "$SEED" \
    --dataset_seed "$DATASET_SEED"
}

run_cold_experiment() {
  _require_variables \
    EXP_NAME COLD_TYPE MODEL_SETTING EXCLUDE_MODALITIES IS_SEQ_EMB \
    RESULT_NAME IS_PLOT \
    PLOT_NAME LOG_NAME LOG_MSG PATIENCE WARM_UP_EPOCHS DELTA SEED
  _prepare_project

  python main.py \
    --setting cold \
    --cold_type "$COLD_TYPE" \
    --exp_name "$EXP_NAME" \
    --res_file_name "$RESULT_NAME" \
    --save_model False \
    --log_file_name "$LOG_NAME" \
    --log_msg "$LOG_MSG" \
    --is_plot "$IS_PLOT" \
    --plot_name "$PLOT_NAME" \
    --model_setting "$MODEL_SETTING" \
    --exclude_modalities "${EXCLUDE_MODALITIES[@]}" \
    --train_setting 4 \
    --val_setting 4 \
    --is_seq_emb "$IS_SEQ_EMB" \
    --lr 2e-5 \
    --wd 1e-6 \
    --dropout 0.1 \
    --patience "$PATIENCE" \
    --warm_up_epochs "$WARM_UP_EPOCHS" \
    --delta "$DELTA" \
    --d_model 128 \
    --ffn_mult 4 \
    --bdcf_blocks 2 \
    --node_pool mean \
    --token_pool mean \
    --smiles_seq_setting deep \
    --smiles_expert_setting proj \
    --freeze_grnade False \
    --batch_size 1 \
    --num_workers 0 \
    --device cuda \
    --seed "$SEED"
}
