# Reproducibility jobs

The organized jobs in this directory reproduce the reported non-case-study
experiments:

```text
cv/                                  stratified five-fold CV (seed 1)
cold/{cold_rna,cold_mole,cold_rm}/   five training seeds per cold-start type
ablation/{full,wo_seq,
          wo_3d_structure,wo_fusion}/ five training seeds per model variant
```

The older scripts at the root of `job_settings/` are retained as historical
experiment records. Use the organized directories above for reproduction.

## Requirements

The scripts are Slurm batch jobs and should normally be submitted with
`sbatch` from the repository root. They are not specific to MobaXterm;
MobaXterm is only one possible SSH client. Any terminal can submit them to a
Linux cluster that provides Slurm, a CUDA GPU, and the project environment.

Before submission:

1. Install the environment and download the required gRNAde checkpoint as
   described in the main `README.md`.
2. Activate the `multistructrsa` environment. Slurm normally exports the
   submission environment to the job; if your cluster does not, add its Conda
   or module initialization commands to the scripts.
3. Create the Slurm output directory with `mkdir -p jobs`.
4. Review the `#SBATCH` resource requests. GPU syntax, partitions, time limits,
   and memory policies vary between clusters.

Example submission:

```bash
sbatch job_settings/cv/stratified_5fold_seed1.sh
sbatch job_settings/cold/cold_rna/seed_1.sh
sbatch job_settings/ablation/wo_3d_structure/seed_1.sh
```

The `#SBATCH` lines are comments to Bash, so a script can also be run with
`bash` on a workstation or inside an existing interactive GPU allocation.
In that case, the user is responsible for providing the CUDA device and enough
memory.

## Seeds and outputs

- Stratified CV uses training seed `1` and dataset seed `2`.
- Every ablation variant uses training seeds `1` through `5` and dataset seed
  `2`, so every variant sees the same five stratified folds.
- Cold-start jobs use training seeds `1` through `5`. They do not pass a
  dataset seed because they consume the committed train/validation/test folds.
- All 15 cold-start jobs append to
  `results/table_results/cold_5seed_reproduction.csv`.
- All 20 ablation jobs append to
  `results/table_results/ablation_5seed_reproduction.csv`.

Run jobs that share a result CSV sequentially. The result writer appends by
reading and rewriting the CSV, so simultaneous jobs can overwrite one
another's rows. A complete cold-start table has 15 rows; a complete ablation
table has 20 rows. Re-running a job appends another row, so archive or rename
an existing reproduction CSV before starting a fresh complete run.

The shared `_reproduction_runner.bash` contains the common `python main.py`
arguments. Each job file keeps the experiment-specific model, seed, output
name, and early-stopping values visible.
