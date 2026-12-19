# Dataset preparation

MultiStructRSA does not redistribute R-SIM source data, reconstructed datasets,
or derived split CSVs. Users must obtain the six source files independently and
comply with the original R-SIM/RSAPred academic-use terms.

The local pipeline reconstructs the 1,439-row aggregate, the 30 original
cold-start train/test files, and the 45 train/validation/test files used by the
experiments. It makes no network requests and does not require the DeepRSMA
cold-fold CSVs.

## Required R-SIM inputs

Obtain these six files independently and place them in `datasets/RSIM/`:

```text
Aptamers_dataset_v1.csv
Repeats_dataset_v1.csv
Ribosomal_dataset_v1.csv
Riboswitch_dataset_v1.csv
Viral_RNA_dataset_v1.csv
miRNA_dataset_v1.csv
```

Official sources:

- [RSAPred GitHub repository](https://github.com/Sowmya-R-Krishnan/RSAPred/)
- [RSAPred web server and Downloadable Training Datasets](https://web.iitm.ac.in/bioinfo2/RSAPred/Predict.html)

The script expects tab-separated files despite the `.csv` extension. If the web
server supplies the datasets as PDFs, they must be converted manually while
preserving the original column names and order, values, numerical precision,
and row order. Exact reconstruction from manually converted PDFs has not been
verified; obtaining the original authorized tab-separated CSV files is
preferable.

Do not place PDFs in `datasets/RSIM/`: the script does not parse or convert
them.

## Included positional metadata

The repository provides four metadata files:

```text
datasets/row_order.pkl
datasets/cold_rna_indices.pkl
datasets/cold_mole_indices.pkl
datasets/cold_rm_indices.pkl
```

`row_order.pkl` is a plain list containing a permutation of the integers 0
through 1438. Each cold-start pickle is a dictionary from `fold1` through
`fold5` to `(train_indices, test_indices)`. These files contain only integer
positions; they contain no RNA sequence, SMILES, affinity, identifier, or other
R-SIM record value. No claim is made that redistribution permission for this
derived positional metadata was explicitly granted.

The fold positions preserve the original predefined DeepRSMA cold-start split
membership and row order. Users do not need to download any DeepRSMA data
files.

## Dependencies and command

The reconstruction was validated with:

```text
Python 3.11.9
numpy 1.26.4
pandas 2.2.2
scikit-learn 1.5.0
```

These versions are included in the root `environment.yml`. From the repository
root:

```bash
conda env create -f environment.yml
conda activate multistructrsa
python datasets/prepare_datasets.py
```

For a minimal existing Python 3.11 environment:

```bash
python -m pip install numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.0
python datasets/prepare_datasets.py
```

The default command reads the six inputs from `datasets/RSIM/`, loads the four
pickles beside the script, and writes all outputs below `datasets/`. It refuses
to overwrite any existing target CSV. Pickle files can execute code when
loaded, so use only the metadata files supplied by this repository.

## Directory layout

Required before preparation:

```text
datasets/
├── prepare_datasets.py
├── row_order.pkl
├── cold_rna_indices.pkl
├── cold_mole_indices.pkl
├── cold_rm_indices.pkl
└── RSIM/
    ├── Aptamers_dataset_v1.csv
    ├── Repeats_dataset_v1.csv
    ├── Ribosomal_dataset_v1.csv
    ├── Riboswitch_dataset_v1.csv
    ├── Viral_RNA_dataset_v1.csv
    └── miRNA_dataset_v1.csv
```

Generated outputs:

```text
datasets/
├── RSIM/
│   └── All_sf_dataset_v1.csv                 # 1 file, 1,439 records
└── blind_test/
    ├── rna/
    │   ├── train_test_splits/                # 10 files
    │   └── train_val_test_splits/            # 15 files
    ├── mole/
    │   ├── train_test_splits/                # 10 files
    │   └── train_val_test_splits/            # 15 files
    └── rm/
        ├── train_test_splits/                 # 10 files
        └── train_val_test_splits/             # 15 files
```

The evaluation code reads `train_val_test_splits` (not the newer experimental
`mole_` pipeline).

## Reconstruction details

The six source files are parsed with pandas' legacy floating-point conversion
and concatenated in the order listed above. The aggregate is then reconstructed
with:

```python
df = df.iloc[row_order].reset_index(drop=True)
```

The aggregate is written as a tab-separated CSV and read back before the split
CSVs are serialized. This write/read round trip is necessary to preserve the
original decimal formatting.

The validation split follows `notebooks/preprocess_cold.ipynb` exactly:

- `GroupShuffleSplit(test_size=0.15)`;
- seed 32 and `Target_RNA_sequence` groups for cold RNA;
- seed 52 and `Molecule_name` groups for cold small molecule;
- seed 26 and RNA-SMILES bipartite connected-component groups for cold both.

No seed search is performed.

## Expected split sizes

| Setting | Fold | Train/test | Final train/validation/test |
| --- | ---: | ---: | ---: |
| RNA | 1 | 1256 / 183 | 1062 / 194 / 183 |
| RNA | 2 | 1196 / 243 | 1014 / 182 / 243 |
| RNA | 3 | 1134 / 305 | 958 / 176 / 305 |
| RNA | 4 | 960 / 479 | 839 / 121 / 479 |
| RNA | 5 | 1210 / 229 | 1034 / 176 / 229 |
| Molecule | 1 | 1139 / 300 | 973 / 166 / 300 |
| Molecule | 2 | 1152 / 287 | 985 / 167 / 287 |
| Molecule | 3 | 1183 / 256 | 1012 / 171 / 256 |
| Molecule | 4 | 1153 / 286 | 982 / 171 / 286 |
| Molecule | 5 | 1129 / 310 | 952 / 177 / 310 |
| Both | 1 | 850 / 112 | 753 / 97 / 112 |
| Both | 2 | 1162 / 54 | 970 / 192 / 54 |
| Both | 3 | 1191 / 34 | 1053 / 138 / 34 |
| Both | 4 | 1112 / 43 | 1035 / 77 / 43 |
| Both | 5 | 1170 / 46 | 1067 / 103 / 46 |

Cold-both train and test sizes need not sum to 1,439 because rows sharing an
RNA or SMILES with the test component are excluded from training.

## Licensing and citations

R-SIM data are not redistributed by MultiStructRSA because of the original
academic licensing restrictions and the authors' request not to publicly
redistribute modified R-SIM data. R-SIM data and every reconstructed or derived
CSV remain subject to the original R-SIM terms and are expressly excluded from
any software license applied to MultiStructRSA. Only preprocessing code and
integer positional metadata are provided.

Please cite:

1. Krishnan, S. R., Roy, A., and Gromiha, M. M. “R-SIM: A Database of
   Binding Affinities for RNA-small Molecule Interactions.” *Journal of
   Molecular Biology* 435(14), 167914 (2023).
   [doi:10.1016/j.jmb.2022.167914](https://doi.org/10.1016/j.jmb.2022.167914)
2. Krishnan, S. R., Roy, A., and Gromiha, M. M. “Reliable method for
   predicting the binding affinity of RNA-small molecule interactions using
   machine learning.” *Briefings in Bioinformatics* 25(2), bbae002 (2024).
   [doi:10.1093/bib/bbae002](https://doi.org/10.1093/bib/bbae002)
3. Huang, Z. et al. “DeepRSMA: a cross-fusion based deep learning method for
   RNA-small molecule binding affinity prediction.” *Bioinformatics* 40(12),
   btae678 (2024).
   [doi:10.1093/bioinformatics/btae678](https://doi.org/10.1093/bioinformatics/btae678)
   Source repository: [Hhhzj-7/DeepRSMA](https://github.com/Hhhzj-7/DeepRSMA).

### Contact

If you encounter any issues with dataset preparation or reproducibility, please contact Victor Gavrilenko at vicgav97@gmail.com.
