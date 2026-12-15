from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from torch_geometric.data import Batch
import os
import h5py # in order to load RNA nucleotide level features (ERNIE-RNA & RiNALMo)
import pandas as pd
import numpy as np

import pickle
import random
import torch

from utils.tools import scale_nonzero

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNA_EMB_PATH = os.path.join(PROJECT_ROOT, "embeddings", "rna", "rna_embeddings_clean.h5")
SEQ_TO_G_PATH = os.path.join(PROJECT_ROOT, "saved_objects", "seq_to_g4.pt")

EXPECTED_SMILES_MODALITIES =("mordred descriptors", "simson","chemberta")
EXPECTED_FEATURE_DIMS = {"mordred descriptors": 1205, "simson": 512, "chemberta": 384}


# RNA & Small molecule pre-computed embeddings files paths
RNA_EMB_PATH = "embeddings/rna/rna_embeddings_clean.h5" # w/o padding
#RNA_EMB_PATH = "embeddings/rna/rna_embeddings_padded.h5" # w padding

# small molecule pre-computer embeddings (for R-SIM dataset)
#SMILES_EMB_PATH = "embeddings/smiles/smiles_embeddings.pkl"
SMILES_EMB_PATH = "embeddings/smiles/smiles_emb.pkl"

SEQ_TO_G_PATH_1 = "saved_objects/seq_to_g1.pt" # single structure, k = 32
SEQ_TO_G_PATH_4 = "saved_objects/seq_to_g4.pt" # single structure, k=3 if len(seq) > 1000, k=8 if len(seq) < 1000 and len(seq) > 100, else k=32

import logging
logger = logging.getLogger(__name__)

def _get_seq_to_g_setting(setting=1):
    if setting == 1:
        return SEQ_TO_G_PATH_1
    elif setting == 4:
        return SEQ_TO_G_PATH_4  
    raise ValueError(f"Unsupported graph featurizer setting: {setting}")

class MolRNADataset(Dataset):
    """
    Dataset that returns:
      (gRNAde_graph, ernie_emb, rinalmo_emb, morgan_fp, mordred_desc, chemberta, simson), label
    """
    def __init__(self, ds_, setting=1, task='training', is_seq_emb=False):
        logger.info(
            f'W/O PADDING -> MolRNACDataset for {task} setting={setting}'
        )

        self.is_seq_emb = is_seq_emb
        self.task = task

        self.data = ds_.reset_index(drop=True).copy()

        self.data["Target_RNA_sequence"] = (
            self.data["Target_RNA_sequence"]
            .str.replace("T", "U")
            .str.replace("Y", "U")
            .str.replace("X", "U")
        )

        self.unique_rna_seqs = self.data["Target_RNA_sequence"].unique().tolist()

        seq_to_g_setting = _get_seq_to_g_setting(setting=setting)
        self.seq_to_g = torch.load(seq_to_g_setting, map_location="cpu")

        # load RNA pre-computed embeddings
        self.rna_emb = h5py.File(RNA_EMB_PATH, "r")

        # load canonical SMILES features
        smiles_features_dict = self.open_pkl(SMILES_EMB_PATH)
        self.smiles_morgan_features = smiles_features_dict["morgan fingerprints"]
        self.mordred_descriptors_features = scale_nonzero(smiles_features_dict["mordred descriptors"])

        # canonical sequence-based SMILES embeddings
        self.smiles_chemberta_features = smiles_features_dict["chemberta"]
        self.smiles_simson_features = smiles_features_dict["simson"]

        # lookup dictionaries for faster lookup
        self.morgan_dict = self.df_to_tensor_dict(self.smiles_morgan_features)
        self.mordred_dict = self.df_to_tensor_dict(self.mordred_descriptors_features)

        # lookup dicts for sequence-based encoders
        self.chemberta_dict = self.df_to_tensor_dict(self.smiles_chemberta_features)
        self.simson_dict = self.df_to_tensor_dict(self.smiles_simson_features)

    @staticmethod
    def collate_fn(batch):
        inputs, y = zip(*batch)
        graphs, ernie, rinalmo, seq_len, morgan, mordred, chemberta, simson = zip(*inputs)

        graphs = Batch.from_data_list(list(graphs))
        mordred = torch.stack(mordred, dim=0)
        morgan = torch.stack(morgan, dim=0)
        chemberta = torch.stack(chemberta, dim=0)
        simson = torch.stack(simson, dim=0)
        y = torch.stack(y, dim=0)

        ernie = torch.stack(ernie, dim=0)
        rinalmo = torch.stack(rinalmo, dim=0)
        seq_len = torch.tensor(seq_len)

        inputs = [graphs, ernie, rinalmo, seq_len, morgan, mordred, chemberta, simson]
        return inputs, y

    def make_loader(self, batch_size=8, shuffle=True, num_workers=0, pin_memory=True):
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=MolRNADataset.collate_fn,
        )
    
    def open_pkl(self, path):
        with open(path, "rb") as f:
            result = pickle.load(f)
        return result

    @staticmethod
    def df_to_tensor_dict(df):
        return {
            row["SMILES"]: torch.tensor(row.iloc[1:].values.astype(np.float32))
            for _, row in df.iterrows()
        }

    def get_df(self):
        return self.data
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        smiles = row["SMILES"]
        rna_seq = row["Target_RNA_sequence"]

        g_obj = self.seq_to_g[rna_seq]
    
        g = g_obj.clone()

        # RNA embeddings
        curr_rna_emb = self.rna_emb[rna_seq]
        seq_len = int(curr_rna_emb["seq_len"][()])

        ernie = torch.from_numpy(curr_rna_emb["ernie"][:]).float()
        rinalmo = torch.from_numpy(curr_rna_emb["rinalmo"][:]).float()

        if self.is_seq_emb:
            ernie = ernie.mean(dim=0)
            rinalmo = rinalmo.mean(dim=0)

        # small molecule features
        chemberta = self.chemberta_dict[smiles]
        simson = self.simson_dict[smiles]
        morgan_fingerprint = self.morgan_dict[smiles]
        mordred_descriptors = self.mordred_dict[smiles]

        y = torch.tensor(row["pKd"], dtype=torch.float32)

        return (g, ernie, rinalmo, seq_len, morgan_fingerprint, mordred_descriptors, chemberta, simson), y

######################################################################################################################

class MolRNADatasetPertubation(MolRNADataset):
    """
    MolRNADataset for the 3D structure perturbation analysis.

    Instead of choosing a random RNA structure independently in __getitem__,
    one complete permutation of the unique RNA structures is used for the
    entire evaluation pass. The permutation is a derangement, so every RNA is
    paired with a different structure and every structure is used exactly once.
    """

    def __init__(self, ds_, setting=1, shuffle_struct=False,
                 task='perturbation analysis', is_seq_emb=False):
        super().__init__(ds_, setting=setting, task=task,
                         is_seq_emb=is_seq_emb)

        self.shuffle_struct = shuffle_struct
        self.struct_permutation = {}
        if self.shuffle_struct:
            self.permute_structures()

    def permute_structures(self, seed=None):
        """Create one seeded, one-to-one permutation of the RNA structures."""
        if len(self.unique_rna_seqs) < 2:
            raise ValueError("At least two unique RNA structures are required")

        rng = random.Random(seed) if seed is not None else random
        permuted_rna_seqs = self.unique_rna_seqs.copy()

        while True:
            rng.shuffle(permuted_rna_seqs)
            if all(rna_seq != permuted_seq for rna_seq, permuted_seq in
                   zip(self.unique_rna_seqs, permuted_rna_seqs)):
                break

        self.struct_permutation = dict(zip(self.unique_rna_seqs, permuted_rna_seqs))
        return self.struct_permutation

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        smiles = row["SMILES"]
        rna_seq = row["Target_RNA_sequence"]

        if self.shuffle_struct:
            if not self.struct_permutation:
                raise RuntimeError("Call permute_structures before evaluation")
            rna_seq_g = self.struct_permutation[rna_seq]
            g_obj = self.seq_to_g[rna_seq_g]
        else:
            g_obj = self.seq_to_g[rna_seq]

        g = g_obj.clone()

        curr_rna_emb = self.rna_emb[rna_seq]
        seq_len = int(curr_rna_emb["seq_len"][()])

        ernie = torch.from_numpy(curr_rna_emb["ernie"][:]).float()
        rinalmo = torch.from_numpy(curr_rna_emb["rinalmo"][:]).float()

        if self.is_seq_emb:
            ernie = ernie.mean(dim=0)
            rinalmo = rinalmo.mean(dim=0)

        chemberta = self.chemberta_dict[smiles]
        simson = self.simson_dict[smiles]
        morgan_fingerprint = self.morgan_dict[smiles]
        mordred_descriptors = self.mordred_dict[smiles]

        y = torch.tensor(row["pKd"], dtype=torch.float32)

        return (g, ernie, rinalmo, seq_len, morgan_fingerprint,
                mordred_descriptors, chemberta, simson), y


########################################################################################################

class MolRNACDatasetChemDiv(Dataset):
    """Dataset for one fixed RNA target paired with many ChemDiv molecules."""

    def __init__(
        self,
        smiles_features_dict,
        target_rna_sequence,
        task="ChemDiv virtual screening",
    ):
        logger.info(
            f"MolRNACDatasetChemDiv for {task} | "
            f"target RNA length={len(target_rna_sequence)}"
        )

        self.task = task
        self.target_rna_sequence = self.normalize_sequence(target_rna_sequence)

        missing_keys = set(EXPECTED_SMILES_MODALITIES) - set(smiles_features_dict)
        if missing_keys:
            raise KeyError(
                "ChemDiv embedding dictionary is missing required keys: "
                f"{sorted(missing_keys)}"
            )

        feature_frames = {}
        present_smiles = {}
        invalid_smiles = {}
        invalid_identifier_rows = {}

        for modality in EXPECTED_SMILES_MODALITIES:
            (
                feature_frames[modality],
                present_smiles[modality],
                invalid_smiles[modality],
                invalid_identifier_rows[modality],
            ) = self.prepare_feature_frame(
                smiles_features_dict[modality], modality
            )

        all_smiles = set().union(*present_smiles.values())
        valid_smiles = set.intersection(*(set(frame.index) for frame in feature_frames.values()))

        # Mordred is the reference only for deterministic output order. Feature
        # matching itself is always done through the explicit SMILES index.
        ordered_smiles = [
            smiles
            for smiles in feature_frames["mordred descriptors"].index
            if smiles in valid_smiles
        ]

        if not ordered_smiles:
            raise ValueError(
                "No ChemDiv molecules have valid Mordred, SimSon, and "
                "ChemBERTa features"
            )

        self.molecules_found = len(all_smiles)
        self.molecules_skipped = self.molecules_found - len(ordered_smiles)
        self.skip_reasons = {}

        for modality in EXPECTED_SMILES_MODALITIES:
            missing = all_smiles - present_smiles[modality]
            invalid = invalid_smiles[modality]
            if missing:
                self.skip_reasons[f"missing {modality}"] = len(missing)
            if invalid:
                self.skip_reasons[f"invalid {modality}"] = len(invalid)
            if invalid_identifier_rows[modality]:
                self.skip_reasons[
                    f"blank SMILES rows in {modality}"
                ] = invalid_identifier_rows[modality]

        self.data = pd.DataFrame(
            {
                "SMILES": ordered_smiles,
                "Target_RNA_sequence": self.target_rna_sequence,
            }
        )

        mordred_frame = scale_nonzero(feature_frames["mordred descriptors"].reset_index()).set_index("SMILES")

        self.mordred = self.frame_to_tensor(mordred_frame, ordered_smiles)
        self.simson = self.frame_to_tensor( feature_frames["simson"], ordered_smiles)
        self.chemberta = self.frame_to_tensor(feature_frames["chemberta"], ordered_smiles)

        self.graph, self.rinalmo, self.seq_len = self.load_rna_features()

        # These modalities were excluded when case_study_model.pt was trained.
        # Zero placeholders preserve MultiStructRSA's established input order.
        self.ernie = torch.zeros((self.seq_len, 768), dtype=torch.float32)
        self.morgan = torch.zeros(1024, dtype=torch.float32)

        logger.info(
            f"ChemDiv alignment complete | found={self.molecules_found}, "
            f"valid={len(self.data)}, skipped={self.molecules_skipped}"
        )

    @staticmethod
    def normalize_sequence(sequence):
        return (
            str(sequence)
            .strip()
            .upper()
            .replace("T", "U")
            .replace("Y", "U")
            .replace("X", "U")
        )

    @staticmethod
    def prepare_feature_frame(frame, modality):

        prepared =frame.copy()
        prepared=prepared.rename(columns={prepared.columns[0]: "SMILES"})

        non_null_identifier = prepared["SMILES"].notna()
        smiles = prepared["SMILES"].astype(str).str.strip()
        valid_identifier = non_null_identifier & smiles.ne("")
        invalid_identifier_rows = int((~valid_identifier).sum())

        duplicate_mask = smiles[valid_identifier].duplicated(keep=False)
        if duplicate_mask.any():
            examples = smiles[valid_identifier][duplicate_mask].unique()[:3]
            raise ValueError(
                f"ChemDiv '{modality}' contains duplicate SMILES, so its "
                f"features cannot be aligned unambiguously. Examples: {list(examples)}"
            )

        feature_columns = list(prepared.columns[1:])
        numeric_features = prepared[feature_columns].apply(pd.to_numeric, errors="coerce")
        finite_features = np.isfinite(numeric_features.to_numpy(dtype=np.float32)).all(axis=1)

        invalid_feature_mask = valid_identifier & ~finite_features
        invalid_smiles = set(smiles[invalid_feature_mask])
        valid_rows = valid_identifier & finite_features

        cleaned = numeric_features.loc[valid_rows].copy()
        cleaned.insert(0, "SMILES", smiles.loc[valid_rows].values)
        cleaned = cleaned.set_index("SMILES")

        return (cleaned,set(smiles[valid_identifier]), invalid_smiles, invalid_identifier_rows)

    @staticmethod
    def frame_to_tensor(frame, ordered_smiles):
        aligned = frame.loc[ordered_smiles]
        values = aligned.to_numpy(dtype=np.float32, copy=True)
        return torch.from_numpy(values)

    def load_rna_features(self):
        seq_to_g = torch.load(SEQ_TO_G_PATH, map_location="cpu")

        graph = seq_to_g[self.target_rna_sequence].clone()
        del seq_to_g

        with h5py.File(RNA_EMB_PATH, "r") as rna_embeddings:
            if self.target_rna_sequence not in rna_embeddings:
                raise KeyError("SLI RNA sequence is missing from the RNA embedding store")

            current_embedding = rna_embeddings[self.target_rna_sequence]
            seq_len = int(current_embedding["seq_len"][()])
            rinalmo = torch.from_numpy(current_embedding["rinalmo"][:]).float()

        return graph, rinalmo, seq_len

    @staticmethod
    def collate_fn(batch):
        inputs, smiles = zip(*batch)
        graphs, ernie, rinalmo, seq_len, morgan, mordred, chemberta, simson = zip(*inputs)

        inputs = [Batch.from_data_list(list(graphs)), torch.stack(ernie, dim=0), torch.stack(rinalmo, dim=0),
                  torch.tensor(seq_len), torch.stack(morgan, dim=0), torch.stack(mordred, dim=0),
                  torch.stack(chemberta, dim=0), torch.stack(simson, dim=0)]
        return inputs, list(smiles)

    def make_loader(self, num_workers=0, pin_memory=True):
        return DataLoader(self,batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, collate_fn=MolRNACDatasetChemDiv.collate_fn)

    def get_df(self):
        return self.data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        inputs = (self.graph, self.ernie, self.rinalmo, self.seq_len, self.morgan, self.mordred[idx], self.chemberta[idx], self.simson[idx],)
        return inputs, self.data.iloc[idx]["SMILES"]


def main():
    
    # dataset object check: load RSIM RNA patamerts dataset and create MolRNADataset object from it
    aptamers_dataset_path = os.path.join('..' ,'datasets', 'RSIM', 'Aptamers_dataset_v1.csv')
    aptamers_df = pd.read_csv(aptamers_dataset_path, sep='\t')
    print(aptamers_df.head())

    molRNAds = MolRNADataset(aptamers_df)
    print(len(molRNAds))
    print(molRNAds[10])
    

    '''
    rna_emb = h5py.File(RNA_EMB_PATH, "r")
    rna_seq = 'GGGAGAGGGUUUAAUUACGAAAGUAAUUGGAUCCGCAAGG'
    seq_len = len(rna_seq)
    max_seq_len = 2922
    grp = rna_emb[rna_seq]
    print(f'seq ernie embedding shape test -> {grp["ernie"].shape}') # (max_len, 768)
    print(f'seq rinalmo embedding shape test -> {grp["rinalmo"].shape}') # (max_len, 1280)

    # senaty checks
    curr_ernie =  torch.from_numpy(np.array(grp["ernie"]))
    curr_rinalmo =  torch.from_numpy(np.array(grp["rinalmo"]))
    
    assert not torch.equal(curr_ernie[len(rna_seq)-1], torch.zeros(768))
    assert not torch.equal(curr_rinalmo[len(rna_seq)-1], torch.zeros(1280))
    if len(rna_seq) != max_seq_len:
        assert torch.equal(curr_ernie[len(rna_seq)], torch.zeros(768))
        assert torch.equal(curr_rinalmo[len(rna_seq)], torch.zeros(1280))
    '''

if __name__ == "__main__":
     main()


