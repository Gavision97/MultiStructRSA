<h2 align="center">
  MultiStructRSA: <ins>Multi</ins>modal Prediction of <ins>R</ins>NA–<ins>S</ins>mall Molecule<br>
  Binding <ins>A</ins>ffinity Using Predicted RNA 3D <ins>Struct</ins>ure
</h2>


<p align="center">
  <img src="MultiStructRSA.png" alt="MultiStructRSA architecture" width="900">
</p>

MultiStructRSA predicts the binding affinity (`pKd`) of an RNA–small-molecule
pair. The RNA branch combines nucleotide-level RiNALMo embeddings with an RNA
3D graph produced from an AlphaFold3 structure and encoded by a pretrained
gRNAde GVP-GNN. A bidirectional cross-attention module fuses the RNA sequence
and structure representations. The molecular branch combines ChemBERTa,
SimSon, and Mordred features, and gated fusion joins the RNA and molecular
representations before regression.

This repository contains the R-SIM experiments used for model development,
including hyperparameter search, sensitivity and ablation studies, stratified
cross-validation, and RNA/molecule cold-start evaluation.

## Environment setup

The experiments were run with Python 3.11.9 and CUDA 12.1. Create the minimal
Conda environment from the repository root:

```bash
conda env create -f environment.yml
conda activate multistructrsa
```

The environment installs the CUDA 12.1 builds of PyTorch 2.3.1 and the
PyTorch Geometric extensions used in the experiments. A CUDA 12.1-compatible
NVIDIA driver is therefore required for GPU execution. Confirm the setup with:

```bash
python -c "import torch, torch_geometric, torch_scatter; print(torch.__version__, torch.version.cuda)"
python main.py --help
```

To update an environment created from an earlier version of the file, run:

```bash
conda env update -n multistructrsa -f environment.yml --prune
```

The prepared RNA embeddings and RNA graph are stored with Git LFS. After
cloning the repository, retrieve them with:

```bash
git lfs install
git lfs pull
```

## Precomputed RNA structural representations

`saved_objects/seq_to_g4.pt` contains precomputed geometric graph
representations generated from AlphaFold 3-predicted RNA structures with the
gRNAde featurization procedure. They are provided to facilitate experimental
reproducibility and remain subject to the AlphaFold 3 Output Terms of Use. See
[`saved_objects/README.md`](saved_objects/README.md) for the transformations,
required notices, usage restrictions, and citation information.

## Dataset preparation and R-SIM licensing

R-SIM source data, reconstructed aggregates, and derived split CSVs are not
redistributed with MultiStructRSA. The R-SIM authors requested that modified
data not be published under their academic-use terms. R-SIM remains subject to
its original terms and is expressly excluded from any software license applied
to this repository.

The `datasets/` directory contains the preprocessing pipeline and positional
index files required to reconstruct the 1,439-row R-SIM dataset and every
experimental cold-start split. Because R-SIM's redistribution restrictions
exclude the underlying data, users must independently obtain the six RNA
subtype datasets. See [`datasets/README.md`](datasets/README.md) for download,
placement, environment, and reconstruction instructions. No DeepRSMA data
download or network access is needed during preprocessing.

After placing the six tab-separated source files in `datasets/RSIM/`, run:

```bash
python datasets/prepare_datasets.py
```

The R-SIM data and every reconstructed or derived CSV remain under the
original R-SIM terms and are excluded from the MultiStructRSA software license.

## Before running an experiment

Run commands from this directory (`Thesis/src`) in the project's Python
environment. A CUDA GPU is strongly recommended. The evaluation code expects
the following prepared artifacts to be present:

- R-SIM data under `datasets/RSIM/`;
- the five cold-start train/validation/test splits under
  `datasets/blind_test/{rna,mole,rm}/train_val_test_splits/`;
- precomputed RNA and molecule features under `embeddings/`;
- the prepared RNA graph at `saved_objects/seq_to_g4.pt`;
- the pretrained gRNAde encoder. Follow the checkpoint download instructions
  in the official
  [geometric-rna-design repository](https://github.com/chaitjo/geometric-rna-design),
  then place `gRNAde_drop3d@0.75_maxlen@500.h5` at
  `saved_objects/gRNAde_checkpoints/gRNAde_drop3d@0.75_maxlen@500.h5`.
  Checkpoints are intentionally excluded from this repository. The raw
  AlphaFold3 predictions used to prepare the R-SIM structures are also
  excluded; the committed RNA graph is the structural input used by these
  experiments.

The organized reproduction jobs are documented in
[`job_settings/README.md`](job_settings/README.md). They deliberately keep the
reported MultiStructRSA configuration fixed.

The batch files use Slurm and are submitted with `sbatch`; they are not tied to
MobaXterm, which is only an SSH client. Users without a Slurm cluster can run
the equivalent `python main.py` commands shown below in an activated
environment on a CUDA-capable workstation.

### Fixed final configuration

| Component | Fixed value |
| --- | --- |
| Model | full MultiStructRSA; trainable gRNAde encoder |
| Active RNA inputs | RiNALMo and gRNAde |
| Active molecule inputs | ChemBERTa, SimSon, and Mordred |
| Optimizer | Adam, learning rate `2e-5`, weight decay `1e-6` |
| Fusion | `d_model=128`, `ffn_mult=4`, 2 blocks, mean node/token pooling |
| Molecule encoders | deep sequence encoder, projection expert encoder |
| Regularization | dropout `0.1` |
| Batch size | `1` |

## Cold-start evaluation

Cold-start evaluation uses the five prepared folds. Choose one cold-start
type:

| CLI value | Evaluation condition |
| --- | --- |
| `cold_rna` | test RNAs are unseen during training |
| `cold_mole` | test molecules are unseen during training |
| `cold_rm` | both test RNAs and test molecules are unseen |

The number of cold-start folds is fixed at five by the prepared split files;
`--k_fold` does not change it.

### Reproduction jobs

`job_settings/cold/` contains one directory per cold-start type and five jobs
per directory, for training seeds 1–5. For example:

```bash
sbatch job_settings/cold/cold_rna/seed_1.sh
sbatch job_settings/cold/cold_mole/seed_1.sh
sbatch job_settings/cold/cold_rm/seed_1.sh
```

The 15 jobs append to one table,
`results/table_results/cold_5seed_reproduction.csv`. Run them sequentially to
avoid concurrent writes to that shared file. The early-stopping parameters are
recorded explicitly in every job and differ by cold-start type.

### Equivalent command line

The following single template can be used instead of the Slurm files. Choose a
`COLD_TYPE` and training `SEED`; the `case` block selects the reported
early-stopping values. No dataset seed is needed because the split files are
already fixed.

```bash
COLD_TYPE=cold_rna
SEED=1

case "$COLD_TYPE" in
  cold_rna)  PATIENCE=15; WARM_UP_EPOCHS=10; DELTA=1e-2 ;;
  cold_mole) PATIENCE=15; WARM_UP_EPOCHS=10; DELTA=1e-3 ;;
  cold_rm)   PATIENCE=20; WARM_UP_EPOCHS=50; DELTA=1e-6 ;;
  *) echo "Unknown cold-start type: $COLD_TYPE" >&2; exit 2 ;;
esac

python main.py \
  --setting cold \
  --cold_type "$COLD_TYPE" \
  --exp_name "multistructrsa_${COLD_TYPE}_seed${SEED}" \
  --res_file_name cold_5seed_reproduction \
  --log_file_name "${COLD_TYPE}_reproduction_seed${SEED}" \
  --log_msg "MultiStructRSA ${COLD_TYPE}; seed=${SEED}" \
  --is_plot False \
  --model_setting full \
  --exclude_modalities morgan ernie \
  --train_setting 4 --val_setting 4 \
  --is_seq_emb False \
  --lr 2e-5 --wd 1e-6 --dropout 0.1 \
  --patience "$PATIENCE" --warm_up_epochs "$WARM_UP_EPOCHS" --delta "$DELTA" \
  --d_model 128 --ffn_mult 4 --bdcf_blocks 2 \
  --node_pool mean --token_pool mean \
  --smiles_seq_setting deep --smiles_expert_setting proj \
  --freeze_grnade False \
  --batch_size 1 --num_workers 0 \
  --device cuda --seed "$SEED"
```

## Stratified k-fold cross-validation

This experiment stratifies the complete R-SIM dataset by binding affinity.

### Reproduction job

```bash
sbatch job_settings/cv/stratified_5fold_seed1.sh
```

### Equivalent command line

On a non-Slurm system, run the equivalent command directly:

```bash
python main.py \
  --setting cv \
  --cv_method all \
  --k_fold 5 \
  --exp_name multistructrsa_stratified_5fold_seed1 \
  --res_file_name stratified_5fold_reproduction \
  --save_predictions True \
  --log_file_name cv_reproduction_seed1 \
  --log_msg "MultiStructRSA stratified 5-fold CV; seed=1; dataset_seed=2" \
  --is_plot False \
  --model_setting full \
  --exclude_modalities morgan ernie \
  --train_setting 4 --val_setting 4 \
  --is_seq_emb False \
  --lr 2e-5 --wd 1e-6 --dropout 0.1 \
  --patience 20 --warm_up_epochs 50 --delta 1e-6 \
  --d_model 128 --ffn_mult 4 --bdcf_blocks 2 \
  --node_pool mean --token_pool mean \
  --smiles_seq_setting deep --smiles_expert_setting proj \
  --freeze_grnade False \
  --batch_size 1 --num_workers 0 \
  --device cuda --seed 1 --dataset_seed 2
```

## Ablation study

The ablation study repeats the same stratified five-fold split for training
seeds 1–5. The 20 Slurm jobs are grouped under:

| Directory | `model_setting` | `is_seq_emb` |
| --- | --- | --- |
| `job_settings/ablation/full/` | `full` | `False` |
| `job_settings/ablation/wo_seq/` | `w/o seq` | `True` |
| `job_settings/ablation/wo_3d_structure/` | `w/o 3D struct` | `True` |
| `job_settings/ablation/wo_fusion/` | `w/o fusion` | `True` |

Each directory contains `seed_1.sh` through `seed_5.sh`. All jobs use
`dataset_seed=2` and append to
`results/table_results/ablation_5seed_reproduction.csv`; run jobs that share
this file sequentially.

To run an ablation without a shell script, reuse the direct stratified-CV
command above, set `--seed` to a value from 1–5, set
`--res_file_name ablation_5seed_reproduction`, and choose the corresponding
`--model_setting` and `--is_seq_emb` values from the table. Set
`--save_predictions False` and update the experiment/log labels to identify the
variant and seed. No model or training hyperparameters should be changed.

## Outputs

The reproduction jobs write:

| Output | Cold start | Stratified CV | Ablation |
| --- | --- | --- | --- |
| Metric summary | `results/table_results/cold_5seed_reproduction.csv` | `results/table_results/stratified_5fold_reproduction.csv` | `results/table_results/ablation_5seed_reproduction.csv` |
| Per-fold predictions | not exported | `results/table_results/stratified_5fold_reproduction/fold_*.csv` | not exported |
| Logs | `results/logs/reproduction/cold-*_reproduction_seed*.log` | `results/logs/reproduction/cv_reproduction_seed1.log` | `results/logs/reproduction/ablation-*_reproduction_seed*.log` |

Summary CSV files contain the mean, standard deviation, and per-fold values for
Pearson correlation, Spearman correlation, RMSE, and R². Reusing a result name
appends another row. Jobs that target the same CSV should be run sequentially,
and an existing reproduction CSV should be archived or renamed before a fresh
complete run.

Run `python main.py --help` to inspect the complete CLI. Options not shown as
user choices above are model or training hyperparameters and should remain at
the fixed values used by the runner scripts.

## RNA-structure perturbation analysis

The manuscript's five-seed perturbation experiment is a single pipeline. Run
the following command from the repository root after the five sets of saved
CV checkpoints have been created:

```bash
python main.py \
  --setting perturbation \
  --model_setting full \
  --model_seeds 1 2 3 4 5 \
  --n_perturbations 100 \
  --k_fold 5 \
  --dataset_seed 2 \
  --seed 1 \
  --val_setting 4 \
  --batch_size 1 \
  --num_workers 0 \
  --device cpu
```

This evaluates all five folds for every model seed, combines fold results,
checks that every model seed used identical structure permutations, and writes
the final `seed_fold_summary.csv`, `seed_summary.csv`, and
`multiseed_run_config.json` files under
`results/table_results/perturbation_analysis_permutation/`. No separate
aggregation command is required.

Fold-parallel Slurm runs are also finalized automatically. Each completed
array task checks whether all expected folds and seeds are present; the last
task performs the same validated aggregation inside
`evaluate/perturbation_analysis.py`.


## Contact

For any questions regarding MultiStructRSA, please feel free to contact
me (Victor) at [vicgav97@gmail.com](mailto:vicgav97@gmail.com).
