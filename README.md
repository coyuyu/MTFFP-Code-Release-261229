# MTFFP: Reproduction Code (de-identified public release, 261229)

This folder contains the analysis scripts for the paper
*MTFFP: multi-domain temporal feature filtering for dynamic fabric style perception from image sequences*.

The scripts are a **de-identified public version**: all machine-specific absolute paths,
local data directories and personal identifiers have been replaced by portable relative
paths under `./data/` and `./output/`. No raw images, subjective scores or feature tables
are included. Place the dataset according to the layout below and run the scripts in order.

The code logic is unchanged from the version used for the reported results. Only the
comments and docstrings are provided here in English (they were reviewed line by line in
the annotated copy before this release).

## Directory layout expected at runtime

```
.
├── 01_extract_features.py      # E1: multi-domain feature extraction from ROI frame sequences
├── 02_subjective_pipeline.py   # S1-S4: subjective score cleaning & reliability analysis
├── 03_build_matrix.py          # E2-E4: feature screening, matrix construction & normalisation
├── 04_model_eval.py            # M1-M5: modelling, LOFO CV, bootstrap CIs, ablations
├── README.md
├── requirements.txt
├── data/                       # <-- place your input data here
│   ├── roi_masks/              #     segmented fabric frames, one folder per fabric (30 frames)
│   ├── subjective_raw/         #     per-rater raw score sheets (.xlsx, named <index>-<rater>.xlsx)
│   └── reference/              #     optional reference tables for cross-checking
│       ├── subjective_mean_train.xlsx
│       ├── subjective_mean_val.xlsx
│       └── cleaned_63_fabrics.xlsx
└── output/                     # <-- all results written here (created automatically)
    ├── features_per_fabric/
    ├── subjective/
    ├── matrix/
    ├── evaluation/
    └── logs/
```

## Running order

```
python 01_extract_features.py
python 02_subjective_pipeline.py
python 03_build_matrix.py
python 04_model_eval.py
```

`01_extract_features.py` and `02_subjective_pipeline.py` are independent and may be run in
either order. `03_build_matrix.py` consumes the output of both and must follow them.
`04_model_eval.py` consumes `03` and `02` and must run last. Output folders are created on
demand.

## Scripts at a glance

| Script | Steps | What it does |
|---|---|---|
| `01_extract_features.py` | E1 | For each fabric, computes 22 static descriptors on each frame (frames 11-30), then derives 12 summary, 10 temporal, 8 frequency and 9 wavelet statistics per descriptor. |
| `02_subjective_pipeline.py` | S1-S4 | Aggregates the ratings of 10 raters, runs the reliability analysis (alpha, ICC, Kendall's W), excludes inconsistent raters, and produces the fabric means with the 63 / 21 train / held-out split. |
| `03_build_matrix.py` | E2-E4 | Intersects the valid feature sets of the 3 reference fabrics, builds the 84-fabric matrix in two variants (`legacy` / `fixed`), drops all-empty, all-zero, duplicated and highly correlated columns, and writes Min-Max normalised versions. |
| `04_model_eval.py` | M1-M5 | Main protocol (select k on the training set, evaluate once on the held-out set), strict leave-one-fabric-out CV, bootstrap confidence intervals, domain ablation and estimator comparison, and the paired Wilcoxon test with Holm correction. |

## Feature extraction summary (E1)

- Uses frames 11-30 (20 frames) of each 30-frame sequence to avoid the fan start-up transient.
- 22 static base descriptors (colour histograms CHH/CSH/CVH, LBP, GLCM and 6 geometric
  measures), each expanded over the 20-frame sequence with 12 summary statistics, plus 10
  temporal, 8 frequency and 9 wavelet derived descriptors.
- `03_build_matrix.py` screens zero, invalid and redundant descriptors and produces the
  final 246-descriptor bank (41 Static + 34 Temporal + 85 Frequency + 86 Wavelet). The
  complete list with definitions and physical interpretation is given in Table 3 of the
  point-by-point response letter.

## Dependencies

See `requirements.txt`. Python 3.9+ is recommended.

## Notes

- If a file under `data/reference/` is unavailable, the corresponding optional cross-check
  step is skipped without affecting the main pipeline.
- `03_build_matrix.py` keeps both the `legacy` and `fixed` feature-resolution variants so
  that the comparison between the two parsing behaviours remains reproducible.
- `04_model_eval.py` reads the `*_raw.csv` matrices written by `03_build_matrix.py`; the
  normalised files are written for reference only.
