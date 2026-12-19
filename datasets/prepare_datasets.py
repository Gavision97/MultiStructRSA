#!/usr/bin/env python3
"""Reconstruct the R-SIM aggregate and MultiStructRSA cold-start splits locally."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


SOURCE_FILES = (
    "Aptamers_dataset_v1.csv",
    "Repeats_dataset_v1.csv",
    "Ribosomal_dataset_v1.csv",
    "Riboswitch_dataset_v1.csv",
    "Viral_RNA_dataset_v1.csv",
    "miRNA_dataset_v1.csv",
)
EXPECTED_COLUMNS = (
    "Entry_ID",
    "SMILES",
    "Target_RNA_sequence",
    "Molecule_name",
    "Molecule_ID",
    "Target_RNA_name",
    "Target_RNA_ID",
    "pKd",
)
SETTINGS = ("rna", "mole", "rm")
VALIDATION_SEEDS = {"rna": 32, "mole": 52, "rm": 26}


def load_pickle(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"Missing positional metadata file: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_row_order(metadata_dir: Path) -> list[int]:
    order = load_pickle(metadata_dir / "row_order.pkl")
    if not isinstance(order, list) or any(type(index) is not int for index in order):
        raise ValueError("row_order.pkl must contain a list of integer indices")
    if len(order) != 1439 or sorted(order) != list(range(1439)):
        raise ValueError("row_order.pkl must be a permutation of the integers 0 through 1438")
    return order


def load_fold_indices(metadata_dir: Path, setting: str) -> dict[str, tuple[list[int], list[int]]]:
    folds = load_pickle(metadata_dir / f"cold_{setting}_indices.pkl")
    expected_keys = {f"fold{fold}" for fold in range(1, 6)}
    if not isinstance(folds, dict) or set(folds) != expected_keys:
        raise ValueError(f"cold_{setting}_indices.pkl must contain fold1 through fold5")

    for key, pair in folds.items():
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"{setting} {key} must contain a (train_indices, test_indices) tuple")
        train_indices, test_indices = pair
        for label, indices in (("train", train_indices), ("test", test_indices)):
            if not isinstance(indices, list) or any(type(index) is not int for index in indices):
                raise ValueError(f"{setting} {key} {label} indices must be a list of integers")
            if len(indices) != len(set(indices)):
                raise ValueError(f"{setting} {key} {label} indices contain duplicates")
            if any(index < 0 or index >= 1439 for index in indices):
                raise ValueError(f"{setting} {key} {label} indices are outside 0 through 1438")
        if set(train_indices) & set(test_indices):
            raise ValueError(f"{setting} {key} train and test indices overlap")
    return folds


def reconstruct_full_dataset(rsim_source_dir: Path, row_order: list[int]) -> pd.DataFrame:
    parts = []
    for filename in SOURCE_FILES:
        path = rsim_source_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing independently obtained R-SIM source file: {path}")
        # The original aggregate used pandas' legacy C-parser float conversion.
        part = pd.read_csv(path, sep="\t", float_precision="legacy")
        if tuple(part.columns) != EXPECTED_COLUMNS:
            raise ValueError(f"Unexpected columns in {path}: {list(part.columns)}")
        parts.append(part)

    concatenated = pd.concat(parts, ignore_index=True)
    if concatenated.shape != (1439, len(EXPECTED_COLUMNS)):
        raise ValueError(f"Expected a 1439x8 concatenation, got {concatenated.shape}")
    if concatenated["Entry_ID"].nunique() != 1439:
        raise ValueError("Entry_ID must be unique across the six R-SIM source files")
    return concatenated.iloc[row_order].reset_index(drop=True)


def cold_both_groups(
    frame: pd.DataFrame,
    rna_col: str = "Target_RNA_sequence",
    molecule_col: str = "SMILES",
) -> np.ndarray:
    """Assign each row to its RNA-SMILES bipartite connected component."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        if node not in parent:
            parent[node] = node
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for _, row in frame[[rna_col, molecule_col]].iterrows():
        union(f"RNA::{row[rna_col]}", f"MOL::{row[molecule_col]}")

    component_ids: dict[str, int] = {}
    groups = []
    for _, row in frame[[rna_col, molecule_col]].iterrows():
        component = find(f"RNA::{row[rna_col]}")
        if component not in component_ids:
            component_ids[component] = len(component_ids)
        groups.append(component_ids[component])
    return np.asarray(groups)


def assert_no_overlap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: tuple[str, ...],
    label: str,
) -> None:
    for column in columns:
        overlap = set(left[column]) & set(right[column])
        if overlap:
            raise ValueError(f"{label} overlap in {column}: {len(overlap)} values")


def split_validation(
    train: pd.DataFrame,
    test: pd.DataFrame,
    setting: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if setting == "rna":
        groups = train["Target_RNA_sequence"]
        cold_columns = ("Target_RNA_sequence",)
    elif setting == "mole":
        groups = train["Molecule_name"]
        cold_columns = ("Molecule_name",)
    else:
        groups = cold_both_groups(train)
        cold_columns = ("Target_RNA_sequence", "SMILES")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=VALIDATION_SEEDS[setting],
    )
    train_positions, validation_positions = next(splitter.split(train, groups=groups))
    inner_train = train.iloc[train_positions].copy()
    validation = train.iloc[validation_positions].copy()

    assert_no_overlap(inner_train, validation, cold_columns, "train/validation")
    assert_no_overlap(inner_train, test, cold_columns, "train/test")
    assert_no_overlap(validation, test, cold_columns, "validation/test")
    if len(inner_train) + len(validation) != len(train):
        raise ValueError("Validation split changed the original training-set size")
    return inner_train, validation, test


def expected_output_paths(output_root: Path) -> list[Path]:
    paths = [output_root / "RSIM" / "All_sf_dataset_v1.csv"]
    for setting in SETTINGS:
        base = output_root / "blind_test" / setting
        for fold in range(1, 6):
            paths.extend(
                [
                    base / "train_test_splits" / f"cold_{setting}_train_fold{fold}.csv",
                    base / "train_test_splits" / f"cold_{setting}_test_fold{fold}.csv",
                    base / "train_val_test_splits" / f"cold_{setting}_train_fold{fold}.csv",
                    base / "train_val_test_splits" / f"cold_{setting}_val_fold{fold}.csv",
                    base / "train_val_test_splits" / f"cold_{setting}_test_fold{fold}.csv",
                ]
            )
    return paths


def write_csv(frame: pd.DataFrame, path: Path, *, separator: str = ",") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep=separator, index=False)


def run(args: argparse.Namespace) -> None:
    output_paths = expected_output_paths(args.output_root)
    existing = [path for path in output_paths if path.exists()]
    if existing:
        preview = "\n  ".join(str(path) for path in existing[:10])
        extra = f"\n  ... and {len(existing) - 10} more" if len(existing) > 10 else ""
        raise FileExistsError(f"Refusing to overwrite existing outputs:\n  {preview}{extra}")

    row_order = load_row_order(args.metadata_dir)
    fold_indices = {
        setting: load_fold_indices(args.metadata_dir, setting) for setting in SETTINGS
    }

    full = reconstruct_full_dataset(args.rsim_source_dir, row_order)
    full_path = args.output_root / "RSIM" / "All_sf_dataset_v1.csv"
    write_csv(full, full_path, separator="\t")

    # Preserve the notebook's aggregate write/read round trip. The default
    # parser affects the exact downstream decimal serialization of some pKd values.
    full = pd.read_csv(full_path, sep="\t")

    summary = []
    for setting in SETTINGS:
        for fold in range(1, 6):
            train_indices, test_indices = fold_indices[setting][f"fold{fold}"]
            train = full.iloc[train_indices].copy()
            test = full.iloc[test_indices].copy()

            if setting == "rna":
                cold_columns = ("Target_RNA_sequence",)
            elif setting == "mole":
                cold_columns = ("Molecule_name",)
            else:
                cold_columns = ("Target_RNA_sequence", "SMILES")
            assert_no_overlap(train, test, cold_columns, "train/test")

            base = args.output_root / "blind_test" / setting
            train_test_dir = base / "train_test_splits"
            write_csv(train, train_test_dir / f"cold_{setting}_train_fold{fold}.csv")
            write_csv(test, train_test_dir / f"cold_{setting}_test_fold{fold}.csv")

            inner_train, validation, unchanged_test = split_validation(train, test, setting)
            final_dir = base / "train_val_test_splits"
            write_csv(inner_train, final_dir / f"cold_{setting}_train_fold{fold}.csv")
            write_csv(validation, final_dir / f"cold_{setting}_val_fold{fold}.csv")
            write_csv(unchanged_test, final_dir / f"cold_{setting}_test_fold{fold}.csv")
            summary.append((setting, fold, len(inner_train), len(validation), len(test)))

    print(f"Generated {len(output_paths)} files under {args.output_root}")
    print("setting fold train validation test")
    for setting, fold, train_size, validation_size, test_size in summary:
        print(f"{setting:7s} {fold:4d} {train_size:5d} {validation_size:10d} {test_size:4d}")


def parse_args() -> argparse.Namespace:
    datasets_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rsim-source-dir",
        type=Path,
        default=datasets_dir / "RSIM",
        help="directory containing the six independently obtained tab-separated CSV files",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=datasets_dir,
        help="directory containing row_order.pkl and the three cold-start index pickles",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=datasets_dir,
        help="dataset tree to create; existing target files are never overwritten",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        run(parse_args())
    except (EOFError, FileNotFoundError, FileExistsError, pickle.UnpicklingError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
