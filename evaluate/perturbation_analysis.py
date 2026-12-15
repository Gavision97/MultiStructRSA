import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import gc
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

from utils.utils import *
from utils.tools import *
from utils.MolRNACDataset import MolRNADatasetPertubation
from models.MultiStructRSA import *

import logging
logger = logging.getLogger(__name__)


CHECKPOINT_ROOT = os.path.join("saved_objects", "cv")
OUTPUT_DIR = os.path.join("results", "table_results", "perturbation_analysis_permutation")

METRICS = ["p", "s", "rmse", "r2"]
RESULT_FILES = ["repeat_metrics.csv", "fold_summary.csv", "sample_predictions.csv", "structure_permutations.csv"]
PERMUTATION_COLUMNS = ["fold", "perturbation", "source_rna_sequence", "perturbed_rna_sequence"]


def _write_csv(frame, path):
    """Write a CSV atomically so parallel fold jobs never expose partial files."""
    temporary_path = f"{path}.{os.getpid()}.tmp"
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def _write_json(data, path):
    temporary_path = f"{path}.{os.getpid()}.tmp"
    with open(temporary_path, "w") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    os.replace(temporary_path, path)


def get_metrics(y_true, y_pred):
    p, s, rmse, r2 = safe_regression_metrics(y_true, y_pred)
    return {"p": float(p), "s": float(s), "rmse": float(rmse), "r2": float(r2)}


def get_summary(fold_results):
    fold_df = pd.DataFrame(fold_results)
    summary = {
        "model_setting": fold_df["model_setting"].iloc[0],
        "n_folds": len(fold_df),
        "n_perturbations": int(fold_df["n_perturbations"].iloc[0]),
    }
    if "model_seed" in fold_df.columns:
        summary["model_seed"] = int(fold_df["model_seed"].iloc[0])

    for metric in METRICS:
        perturbation_values = fold_df[f"perturbation_{metric}_mean"].to_numpy(dtype=float)
        mean_prediction_values = fold_df[f"mean_prediction_{metric}"].to_numpy(dtype=float)

        summary[f"perturbation_{metric}_mean_across_folds"] = float(np.mean(perturbation_values))
        summary[f"perturbation_{metric}_std_across_folds"] = float(np.std(perturbation_values))
        summary[f"mean_prediction_{metric}_mean_across_folds"] = float(np.mean(mean_prediction_values))
        summary[f"mean_prediction_{metric}_std_across_folds"] = float(np.std(mean_prediction_values))

    return pd.DataFrame([summary])


def save_results(output_dir, repeat_results, fold_results, sample_results,
                 permutation_results):
    os.makedirs(output_dir, exist_ok=True)

    _write_csv(pd.DataFrame(repeat_results),
               os.path.join(output_dir, "repeat_metrics.csv"))
    _write_csv(pd.DataFrame(fold_results),
               os.path.join(output_dir, "fold_summary.csv"))
    _write_csv(pd.DataFrame(sample_results),
               os.path.join(output_dir, "sample_predictions.csv"))
    _write_csv(pd.DataFrame(permutation_results),
               os.path.join(output_dir, "structure_permutations.csv"))
    _write_csv(get_summary(fold_results),
               os.path.join(output_dir, "summary.csv"))


def aggregate_fold_results(input_dir, n_folds=5, require_complete=True):
    """Combine ``fold_1`` ... ``fold_N`` outputs into their parent directory.

    When ``require_complete`` is false, this is safe to call at the end of
    every Slurm array task: it simply returns until the final fold is present.
    """
    fold_dirs = [
        os.path.join(input_dir, f"fold_{fold}")
        for fold in range(1, n_folds + 1)
    ]
    missing = [
        os.path.join(fold_dir, filename)
        for fold_dir in fold_dirs
        for filename in RESULT_FILES
        if not os.path.isfile(os.path.join(fold_dir, filename))
    ]
    if missing:
        if require_complete:
            raise FileNotFoundError(f"Missing fold result files: {missing}")
        return False

    combined = {}
    for filename in RESULT_FILES:
        frame = pd.concat(
            [pd.read_csv(os.path.join(fold_dir, filename))
             for fold_dir in fold_dirs],
            ignore_index=True,
        )
        if "fold" in frame.columns:
            sort_columns = ["fold"]
            for column in ("perturbation", "source_index"):
                if column in frame.columns:
                    sort_columns.append(column)
            frame = frame.sort_values(sort_columns).reset_index(drop=True)
        combined[filename] = frame

    fold_summary = combined["fold_summary.csv"]
    expected_folds = list(range(1, n_folds + 1))
    observed_folds = sorted(fold_summary["fold"].astype(int).tolist())
    if observed_folds != expected_folds:
        raise ValueError(
            f"Expected fold summaries {expected_folds}, got {observed_folds}")
    if fold_summary["n_perturbations"].nunique() != 1:
        raise ValueError("Fold results use different perturbation counts")

    for filename, frame in combined.items():
        _write_csv(frame, os.path.join(input_dir, filename))
    _write_csv(get_summary(fold_summary.to_dict(orient="records")),
               os.path.join(input_dir, "summary.csv"))

    first_config_path = os.path.join(fold_dirs[0], "run_config.json")
    if os.path.isfile(first_config_path):
        with open(first_config_path) as handle:
            config = json.load(handle)
        config["folds"] = expected_folds
        config["output_dir"] = input_dir
        config["aggregated_from"] = fold_dirs
        _write_json(config, os.path.join(input_dir, "run_config.json"))

    logger.info("Aggregated %s perturbation folds in %s", n_folds, input_dir)
    return True


def aggregate_multiseed_results(input_dir, model_seeds, n_folds=5,
                                require_complete=True):
    """Combine completed ``seed_N`` directories and verify matched shuffles."""
    model_seeds = [int(model_seed) for model_seed in model_seeds]
    if not model_seeds or len(model_seeds) != len(set(model_seeds)):
        raise ValueError("model_seeds must contain unique seed identifiers")

    required_paths = []
    for model_seed in model_seeds:
        seed_dir = os.path.join(input_dir, f"seed_{model_seed}")
        required_paths.extend([
            os.path.join(seed_dir, "fold_summary.csv"),
            os.path.join(seed_dir, "structure_permutations.csv"),
        ])
    missing = [path for path in required_paths if not os.path.isfile(path)]
    if missing:
        if require_complete:
            raise FileNotFoundError(f"Missing seed result files: {missing}")
        return False

    seed_frames = []
    reference_permutations = None
    expected_folds = list(range(1, n_folds + 1))
    for model_seed in model_seeds:
        seed_dir = os.path.join(input_dir, f"seed_{model_seed}")
        fold_df = pd.read_csv(os.path.join(seed_dir, "fold_summary.csv"))
        observed_folds = sorted(fold_df["fold"].astype(int).tolist())
        if observed_folds != expected_folds:
            raise ValueError(
                f"Seed {model_seed} does not contain folds {expected_folds}")
        if "model_seed" not in fold_df.columns or not (
                fold_df["model_seed"] == model_seed).all():
            raise ValueError(
                f"Incorrect model_seed metadata for seed {model_seed}")
        seed_frames.append(fold_df)

        permutations = pd.read_csv(
            os.path.join(seed_dir, "structure_permutations.csv")
        )[PERMUTATION_COLUMNS]
        permutations = permutations.sort_values(
            PERMUTATION_COLUMNS).reset_index(drop=True)
        if reference_permutations is None:
            reference_permutations = permutations
        elif not permutations.equals(reference_permutations):
            raise ValueError(
                f"Seed {model_seed} did not use the matched permutations")

    seed_fold_summary = pd.concat(seed_frames, ignore_index=True)
    seed_fold_summary = seed_fold_summary.sort_values(
        ["model_seed", "fold"]).reset_index(drop=True)
    if seed_fold_summary["n_perturbations"].nunique() != 1:
        raise ValueError("Model seeds use different perturbation counts")
    _write_csv(seed_fold_summary,
               os.path.join(input_dir, "seed_fold_summary.csv"))

    seed_rows = []
    for model_seed, fold_df in seed_fold_summary.groupby(
            "model_seed", sort=True):
        row = {
            "model_seed": int(model_seed),
            "n_folds": len(fold_df),
            "n_perturbations": int(fold_df["n_perturbations"].iloc[0]),
        }
        for metric in METRICS:
            row[f"perturbation_{metric}"] = float(
                fold_df[f"perturbation_{metric}_mean"].mean())
        seed_rows.append(row)
    seed_summary = pd.DataFrame(seed_rows)
    _write_csv(seed_summary, os.path.join(input_dir, "seed_summary.csv"))

    paired_test_path = os.path.join(input_dir, "paired_t_tests.csv")
    if os.path.isfile(paired_test_path):
        os.remove(paired_test_path)

    config = {
        "model_seeds": model_seeds,
        "n_model_seeds": len(seed_summary),
        "n_folds_per_seed": n_folds,
        "n_perturbations": int(seed_summary["n_perturbations"].iloc[0]),
        "aggregation": (
            "perturbation metrics averaged over folds within each model seed"
        ),
        "matched_permutations_across_seeds": True,
    }
    _write_json(config,
                os.path.join(input_dir, "multiseed_run_config.json"))
    logger.info("Aggregated perturbation seeds %s in %s", model_seeds,
                input_dir)
    return True


def finalize_perturbation_outputs(output_dir, n_folds=5,
                                  expected_model_seeds=None):
    """Automatically finalize array outputs when their last task completes."""
    result_dir = os.path.normpath(output_dir)
    result_name = os.path.basename(result_dir)

    if result_name.startswith("fold_"):
        result_dir = os.path.dirname(result_dir)
        if not aggregate_fold_results(
                result_dir, n_folds=n_folds, require_complete=False):
            return False
        result_name = os.path.basename(result_dir)

    if result_name.startswith("seed_") and expected_model_seeds:
        return aggregate_multiseed_results(
            os.path.dirname(result_dir), expected_model_seeds,
            n_folds=n_folds, require_complete=False)
    return True


def perturbation_analysis(dataset=None, model_setting="full", val_setting=4,
                          dropout=0.1, exclude_modalities=None,
                          freeze_grnade=False, smiles_seq_setting='deep',
                          smiles_expert_setting='proj', batch_size=1,
                          num_workers=0, is_seq_emb=False, d_model=128,
                          ffn_mult=4, bdcf_blocks=2, node_pool='mean',
                          token_pool='mean', n=5, n_perturbations=50,
                          device="cuda", dataset_seed=2, seed=1, folds=None,
                          checkpoint_root=CHECKPOINT_ROOT, output_dir=OUTPUT_DIR,
                          fold_datasets=None, checkpoint_dir=None,
                          checkpoint_pattern="model_fold{fold}.pt",
                          model_seed=None, expected_model_seeds=None):
    """
    Evaluate fixed CV checkpoints using complete permutations of RNA structures.

    For every perturbation, the unique RNA structures in the held-out fold are
    permuted one-to-one. The mapping is fixed for the complete evaluation pass,
    has no unchanged RNA-to-structure pairs, and is reproducible from the
    perturbation seed. Only perturbed structures are evaluated.
    """

    logger.info(
        f'K folds:{n}, perturbations:{n_perturbations}, seed:{seed}, '
        f'dataset seed:{dataset_seed}, batch size:{batch_size}, '
        f'model setting:{model_setting}'
    )

    selected_folds = folds if folds else list(range(1, n + 1))

    invalid_folds = [fold for fold in selected_folds if fold < 1 or fold > n]
    if invalid_folds:
        raise ValueError(f"Invalid folds: {invalid_folds}")

    if fold_datasets is None:
        if dataset is None:
            raise ValueError("dataset is required for stratified CV evaluation")
        all_df = dataset
        Y = all_df["pKd"].to_numpy(dtype=np.float32)
        skf = regressor_stratified_cv(
            n_splits=n, n_repeats=1, random_state=dataset_seed,
            group_count=5, strategy="uniform")
        cv_splits = list(skf.split(np.zeros(len(Y)), Y))
        evaluation_folds = [
            (fold, test_index, all_df.iloc[test_index].reset_index(drop=True))
            for fold, (_, test_index) in enumerate(cv_splits, start=1)
        ]
    else:
        missing_folds = set(range(1, n + 1)) - set(fold_datasets)
        if missing_folds:
            raise ValueError(
                f"Missing predefined fold datasets: {sorted(missing_folds)}")
        evaluation_folds = [
            (fold, np.arange(len(fold_datasets[fold])),
             fold_datasets[fold].reset_index(drop=True))
            for fold in range(1, n + 1)
        ]

    repeat_results = []
    fold_results = []
    sample_results = []
    permutation_results = []

    for fold, test_index, test_df in evaluation_folds:
        if fold not in selected_folds:
            continue

        set_seed(seed)

        test_ds = MolRNADatasetPertubation(
            test_df, setting=val_setting, shuffle_struct=False,
            task="perturbation analysis", is_seq_emb=is_seq_emb)
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            collate_fn=MolRNADatasetPertubation.collate_fn,
            num_workers=num_workers)

        if checkpoint_dir is None:
            checkpoint_path = os.path.join(
                checkpoint_root, model_setting, f"model_fold{fold}.pt")
        else:
            checkpoint_name = checkpoint_pattern.format(
                fold=fold, model_seed=model_seed)
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        model = choose_model_setting(
            option=model_setting, exclude_modalities=exclude_modalities,
            freeze_grnade=freeze_grnade, dropout=dropout,
            smiles_seq_setting=smiles_seq_setting,
            smiles_expert_setting=smiles_expert_setting, d_model=d_model,
            ffn_mult=ffn_mult, bdcf_blocks=bdcf_blocks,
            node_pool=node_pool, token_pool=token_pool).to(device)

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        logger.info(
            f'Fold number {fold}/{n}; test len:{len(test_loader.dataset)}; '
            f'unique RNA structures:{len(test_ds.unique_rna_seqs)}; '
            f'checkpoint:{checkpoint_path}'
        )

        perturbation_predictions = np.empty(
            (n_perturbations, len(test_df)), dtype=np.float32)
        current_fold_repeat_results = []
        y_true = None

        test_ds.shuffle_struct = True
        for perturbation in range(1, n_perturbations + 1):
            # The same fold/repetition receives the same permutation for every
            # model setting, while different repetitions receive new mappings.
            permutation_seed = seed + perturbation
            struct_permutation = test_ds.permute_structures(seed=permutation_seed)

            if len(set(struct_permutation.values())) != len(struct_permutation):
                raise RuntimeError("The structure permutation is not one-to-one")
            if any(rna_seq == struct_seq for rna_seq, struct_seq in
                   struct_permutation.items()):
                raise RuntimeError("The structure permutation contains a fixed point")

            for rna_seq, perturbed_rna_seq in struct_permutation.items():
                permutation_row = {
                    "model_setting": model_setting,
                    "fold": fold,
                    "perturbation": perturbation,
                    "source_rna_sequence": rna_seq,
                    "perturbed_rna_sequence": perturbed_rna_seq,
                }
                if model_seed is not None:
                    permutation_row["model_seed"] = model_seed
                permutation_results.append(permutation_row)

            repeat_y_true, repeat_y_pred = predict(model, test_loader, device)
            if y_true is None:
                y_true = repeat_y_true
            elif not np.array_equal(repeat_y_true, y_true):
                raise RuntimeError(
                    f"Target order changed in fold {fold}, perturbation {perturbation}")

            perturbation_predictions[perturbation - 1] = repeat_y_pred
            perturbation_metrics = get_metrics(y_true, repeat_y_pred)
            repeat_row = {
                "model_setting": model_setting,
                "fold": fold,
                "perturbation": perturbation,
                **perturbation_metrics,
            }
            if model_seed is not None:
                repeat_row["model_seed"] = model_seed
            repeat_results.append(repeat_row)
            current_fold_repeat_results.append(repeat_row)

            logger.info(
                f'[Fold {fold}/{n}] completed perturbation '
                f'{perturbation}/{n_perturbations}')

        mean_predictions = np.mean(perturbation_predictions, axis=0)
        std_predictions = np.std(perturbation_predictions, axis=0)
        mean_prediction_metrics = get_metrics(y_true, mean_predictions)
        current_fold_repeat_df = pd.DataFrame(current_fold_repeat_results)

        fold_row = {
            "model_setting": model_setting,
            "fold": fold,
            "n_test_samples": len(test_df),
            "n_unique_rna_structures": len(test_ds.unique_rna_seqs),
            "n_perturbations": n_perturbations,
        }
        if model_seed is not None:
            fold_row["model_seed"] = model_seed
        for metric in METRICS:
            fold_row[f"perturbation_{metric}_mean"] = float(
                current_fold_repeat_df[metric].mean())
            fold_row[f"perturbation_{metric}_std"] = float(
                current_fold_repeat_df[metric].std(ddof=0))
            fold_row[f"mean_prediction_{metric}"] = mean_prediction_metrics[metric]
        fold_results.append(fold_row)

        for sample_idx, source_idx in enumerate(test_index):
            row = test_df.iloc[sample_idx]
            sample_row = {
                "model_setting": model_setting,
                "fold": fold,
                "source_index": int(source_idx),
                "SMILES": row["SMILES"],
                "Target_RNA_sequence": row["Target_RNA_sequence"],
                "ground_truth_pKd": float(y_true[sample_idx]),
                "perturbed_prediction_mean": float(mean_predictions[sample_idx]),
                "perturbed_prediction_std": float(std_predictions[sample_idx]),
            }
            if model_seed is not None:
                sample_row["model_seed"] = model_seed
            for perturbation in range(1, n_perturbations + 1):
                sample_row[f"perturbed_prediction_{perturbation}"] = float(
                    perturbation_predictions[perturbation - 1, sample_idx])
            sample_results.append(sample_row)

        save_results(output_dir, repeat_results, fold_results, sample_results,
                     permutation_results)

        if hasattr(test_ds, "rna_emb"):
            test_ds.rna_emb.close()
        del test_loader, test_ds, model
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    summary = get_summary(fold_results)
    logger.info(f"Completed perturbation analysis\n{summary.to_string(index=False)}")
    finalize_perturbation_outputs(
        output_dir, n_folds=n,
        expected_model_seeds=expected_model_seeds,
    )
    return summary.to_dict(orient="records")[0]
