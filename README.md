# MTFFP: Reproduction Code

Analysis code for the paper *MTFFP: multi-domain temporal feature filtering for dynamic fabric style perception from image sequences*.

The four scripts reproduce, in order, multi-domain feature extraction, subjective-data processing, feature-matrix construction and model evaluation. Raw images, subjective scores and feature tables are not redistributed; place the dataset under `data/` as shown below.

## Directory layout

```
.
├── 01_extract_features.py
├── 02_subjective_pipeline.py
├── 03_build_matrix.py
├── 04_model_eval.py
├── requirements.txt
├── data/                       # input (not included)
│   ├── roi_masks/              # ROI-segmented frames, one folder per fabric (30 frames)
│   ├── subjective_raw/         # per-rater score sheets (.xlsx, named <index>-<rater>.xlsx)
│   └── reference/              # optional cross-check tables
│       ├── subjective_mean_train.xlsx
│       ├── subjective_mean_val.xlsx
│       └── cleaned_63_fabrics.xlsx
└── output/                     # created on demand
    ├── features_per_fabric/
    ├── subjective/
    ├── matrix/
    ├── evaluation/
    └── logs/
```

## Usage

```bash
pip install -r requirements.txt
python 01_extract_features.py
python 02_subjective_pipeline.py
python 03_build_matrix.py
python 04_model_eval.py
```

`01` and `02` are independent; `03` consumes the output of both, and `04` runs last.

## Scripts

| Script | Steps | What it does |
|---|---|---|
| `01_extract_features.py` | E1 | Computes 22 static descriptors on each frame (frames 11-30) and expands each into 12 summary, 10 temporal, 8 frequency and 9 wavelet statistics. |
| `02_subjective_pipeline.py` | S1-S4 | Aggregates the ratings of 10 raters, runs the reliability analysis (alpha, ICC, Kendall's W), excludes inconsistent raters and builds the 63 / 21 train / held-out split. |
| `03_build_matrix.py` | E2-E4 | Screens valid features, builds the 84-fabric matrix in two variants (`legacy` / `fixed`), drops empty, constant, duplicated and highly correlated columns, and writes Min-Max normalised versions. |
| `04_model_eval.py` | M1-M5 | Main protocol (select k on the training set, evaluate once on the held-out set), leave-one-fabric-out CV, bootstrap confidence intervals, domain ablation, estimator comparison and the paired Wilcoxon test with Holm correction. |

## Descriptor bank

The final bank contains 246 descriptors: 41 Static, 34 Temporal, 85 Frequency and 86 Wavelet. Definitions, calculation methods and physical interpretation are given in Supplementary Table S1 and the parameters of the 84 fabrics in Supplementary Table S2 (Supplementary Material).

## Notes

- A missing file under `data/reference/` skips only the corresponding cross-check.
- `03_build_matrix.py` writes both the `legacy` and `fixed` feature-matrix variants.
- `04_model_eval.py` reads the `*_raw.csv` matrices from `03_build_matrix.py`; the normalised files are written for reference.
