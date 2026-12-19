# Precomputed RNA structural graphs

`seq_to_g4.pt` is a PyTorch serialization of RNA-sequence-to-graph
mappings used by MultiStructRSA. Each value is a single-conformer
`torch_geometric.data.Data` graph generated from an RNA 3D structure predicted
with [AlphaFold 3](https://github.com/google-deepmind/alphafold3) and
featurized with the
[gRNAde](https://github.com/chaitjo/geometric-rna-design) geometric graph
procedure. It is provided to facilitate experimental reproducibility; it does
not contain AlphaFold 3 model parameters.

## Transformation of the AlphaFold 3 output

The original preparation workflow made the following modifications to the
AlphaFold 3 structure predictions:

1. AlphaFold 3 mmCIF predictions were converted to PDB with Biopython's
   `MMCIFParser` and `PDBIO`. Of the five predicted models available for each
   RNA, only `model_0` was selected for this artifact.
2. Input sequence keys were normalized by replacing `T`, `X`, and `Y` with
   `U`. This reduced 295 inputs to 294 unique sequence keys because one
   normalized sequence was duplicated.
3. PDB coordinates were centered and reduced to gRNAde's three-bead
   nucleotide representation: P, C4', and N1 for pyrimidines or N9 for
   purines. Non-canonical residues and missing atoms were represented by masks;
   edges touching masked residues were removed.
4. The gRNAde `RNAGraphFeaturizer` was run in `split="test"` mode with one
   conformer, so no training-time coordinate noise or stochastic 3D dropout
   was applied. Secondary-structure extraction and 2D base-pair edges were
   disabled in the local featurizer used to create this file.
5. Each graph combines bidirectional sequence-proximity edges and 3D
   k-nearest-neighbor edges computed from nucleotide centroids. The same
   adaptive neighborhood size was used for both edge sets: `k=32` for
   sequences of at most 100 nucleotides, `k=8` for lengths 101–1000, and `k=3`
   for lengths above 1000. Duplicate edges were coalesced and the graph was
   made undirected.
6. Each nucleotide stores 15 scalar node features (sine/cosine encodings of
   local backbone dihedrals and bond angles plus log bond lengths) and four 3D
   vector features (P→C4', C4'→N, and forward/backward C4' chain directions).
   Each edge stores 132 scalar features (edge-type one-hot values, 32 radial
   basis functions for each of the three bead-to-bead distances, and 32
   sinusoidal sequence-offset features) and three normalized 3D displacement
   vectors. The serialized graphs also contain connectivity, integer
   nucleotide labels, sequence masks, and conformer masks. Non-finite feature
   values were replaced with finite values by the featurizer.

The resulting graph tensors are modifications and adaptations substantially
derived from AlphaFold 3 Output. They are not the original mmCIF/PDB files.

## AlphaFold 3 terms

Use and redistribution of these representations are subject to Google's
[AlphaFold 3 Output Terms of Use](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md),
including its non-commercial-use restrictions, required notices, prohibited
uses, and citation requirement. If you have agreed to the
[AlphaFold 3 Model Parameters Terms of Use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md),
those terms govern your use of Output as described by Google; also review the
[Model Parameters Prohibited Use Policy](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md).
Users are responsible for determining and maintaining their own compliance
with the applicable terms.

The required accompanying documents are:

- [`OUTPUT_TERMS_OF_USE.md`](OUTPUT_TERMS_OF_USE.md), an unmodified copy of
  Google's official AlphaFold 3 Output Terms of Use; and
- [`LEGALLY_BINDING_TERMS_OF_USE.txt`](LEGALLY_BINDING_TERMS_OF_USE.txt), the
  notice prescribed by Google for redistributed Output.

`seq_to_g4.pt` and all other AlphaFold 3-derived representations remain subject to the applicable AlphaFold 3 terms of use. No rights or permissions beyond those provided by Google's applicable terms are granted by MultiStructRSA.

## Citations

Abramson, J., et al. (2024). Accurate structure prediction of biomolecular
interactions with AlphaFold 3. *Nature*, 630, 493–500.
https://doi.org/10.1038/s41586-024-07487-w

Joshi, C. K., et al. (2025). gRNAde: Geometric Deep Learning for 3D RNA
Inverse Design. *International Conference on Learning Representations
(ICLR)*.
https://arxiv.org/abs/2305.14749
