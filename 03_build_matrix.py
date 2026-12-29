# -*- coding: utf-8 -*-
"""
Steps E2-E4: valid-feature screening, common-feature intersection, matrix assembly and cleaning.

E2  For each of the 3 reference training fabrics (B1-1, B4-1, B7-1), drop zero-valued features
    and de-duplicate by value to obtain the valid feature set of that fabric.
E3  Intersect the three valid feature sets to obtain the common valid features and rebuild the
    feature matrix for all 84 fabrics. Two versions are written:
      (a) 'legacy': original greedy regex lookup (mis-assigns wavelet and some temporal descriptors to 0);
      (b) 'fixed' : exact lookup by feature name (corrected version).
E4  Cleaning: drop all-empty, all-zero, exactly duplicated and highly correlated columns (|r| > 0.95);
    then Min-Max normalise the training set and the held-out set separately.

Input (see README.md):
    output/features_per_fabric/features_<fabric_id>.xlsx (sheet 'feature_stats')
Output:
    output/matrix/  feature matrices and diagnostic tables
"""
import os
import re
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Public-release configuration
# Place your own data under ./data/ following the layout in README.md;
# all generated results are written under ./output/.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

FEAT_DIR = os.path.join(ROOT, "output", "features_per_fabric")
OUT = os.path.join(ROOT, "output", "matrix")
LOG = os.path.join(ROOT, "output", "logs")

REF_FABRICS = ['B1-1', 'B4-1', 'B7-1']  # 3 reference fabrics (manuscript Section 3.4 / Fig. 2 (a)-(c))
STATIC = ['CHH_Sum', 'CHH_Mean', 'CHH_Median', 'CSH_Sum', 'CSH_Mean', 'CSH_Median',
          'CVH_Sum', 'CVH_Mean', 'CVH_Median', 'LBP_Sum', 'LBP_Mean', 'LBP_Median',
          'GLCM_Contrast', 'GLCM_Correlation', 'GLCM_Energy', 'GLCM_Homogeneity',
          'area', 'perimeter', 'circularity', 'aspect_ratio', 'solidity', 'convexity']  # 22 static base features
STATS12 = ['max', 'min', 'mean', 'median', 'std', 'range', 'q1', 'q3', 'iqr', 'diff_mean', 'diff_max', 'diff_std']


def all_ids():
    """84 fabric IDs: B1-1..B7-9 (63) + C1-1..C7-3 (21)."""
    ids = []
    for z in range(1, 8):
        ids += [f"B{z}-{i}" for i in range(1, 10)]
        ids += [f"C{z}-{i}" for i in range(1, 4)]
    return ids


def load_table(fid):
    """Read the feature table of one fabric; returns None if the file does not exist.

    Naming convention: E1 writes wavelet names as <feat>_wavelet_<stat> (single wavelet);
    they are normalised here to <feat>_wavelet_wavelet_<stat> (double wavelet) to match the
    naming used downstream and in the descriptor list (e.g. solidity_wavelet_wavelet_entropy).
    """
    p = os.path.join(FEAT_DIR, f"features_{fid}.xlsx")
    if not os.path.exists(p):
        return None
    df = pd.read_excel(p, sheet_name='feature_stats')
    d = dict(zip(df['feature_name'], df['value'].astype(float)))
    # restore the 'wavelet prefix repeated twice' naming convention
    out = {}
    for k, v in d.items():
        if '_wavelet_' in k and not k.split('_wavelet_', 1)[1].startswith('wavelet_'):
            k = k.replace('_wavelet_', '_wavelet_wavelet_', 1)
        out[k] = v
    return out


def legacy_resolve(name, values):
    """Value lookup by the original greedy regex parser (the legacy version).

    The parsed base feature must be one of the 22 static base features, otherwise 0 is returned.
    Because wavelet names carry the double wavelet prefix, the greedy match may take the base
    name as <feat>_wavelet, which is not in STATIC and is therefore scored 0 (known legacy-version defect).
    """
    m = re.match(r'(.+)_(max|min|mean|median|std|range|q1|q3|iqr|diff_mean|diff_max|diff_std)', name)
    if m:
        base, stat = m.group(1), m.group(2)
        return values.get(f'{base}_{stat}', 0.0) if base in STATIC else 0.0
    m = re.match(r'(.+)_(time|freq)_(.+)', name)
    if m:
        base, dom, stat = m.group(1), m.group(2), m.group(3)
        return values.get(f'{base}_{dom}_{stat}', 0.0) if base in STATIC else 0.0
    m = re.match(r'(.+)_wavelet_(.+)', name)
    if m:
        base, stat = m.group(1), m.group(2)
        return values.get(f'{base}_wavelet_{stat}', 0.0) if base in STATIC else 0.0
    return 0.0


def fixed_resolve(name, values):
    """Exact lookup by feature name (the fixed version)."""
    return values.get(name, 0.0)


def clean_table(df, id_col='fabric_id', corr_thr=0.95):
    """Clean the table: drop all-empty, all-zero, duplicated and highly correlated columns (|r| > corr_thr).

    Correlated-column rule: scan the features in their original column order; drop a column when
    its correlation with an already retained column exceeds the threshold. Returns (table, {dropped: reason}).
    """
    feats = [c for c in df.columns if c != id_col]
    X = df[feats]
    drop = {}
    a = [c for c in feats if X[c].notna().any()]               # at least one non-missing value
    for c in feats:
        if c not in a:
            drop[c] = 'all_empty'
    b = [c for c in a if not (X[c].fillna(0) == 0).all()]      # not all zero
    for c in a:
        if c not in b:
            drop[c] = 'all_zero'
    seen, keep = {}, []
    for c in b:
        key = tuple(np.round(X[c].fillna(-9e9).values, 12))    # value fingerprint for duplicate detection
        if key in seen:
            drop[c] = f'duplicate_of_{seen[key]}'
        else:
            seen[key] = c
            keep.append(c)
    Z = X[keep].astype(float)
    corr = Z.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))  # upper triangle only
    pairs = upper.stack()
    for (c1, c2) in pairs[pairs > corr_thr].index.tolist():
        if c2 in Z.columns and c2 not in drop:
            drop[c2] = f'corr_with_{c1}_gt_{corr_thr}'
    final = [c for c in keep if c not in drop]
    return df[[id_col] + final].copy(), drop


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOG, exist_ok=True)
    ids = all_ids()
    tables = {}
    for fid in ids:
        t = load_table(fid)
        if t is None:
            print(f"Missing {fid}")
            continue
        tables[fid] = t
    print(f"Loaded feature tables for {len(tables)} fabrics, {len(next(iter(tables.values())))} dims each")

    # ---------- E2 valid feature sets of the reference fabrics ----------
    valid_sets = {}
    e2_rows = []
    for fid in REF_FABRICS:
        t = tables[fid]
        s = pd.Series(t)
        s = s[s != 0]                       # drop zeros
        s = s.sort_values()                 # sort by value
        s = s[~s.duplicated(keep='first')]  # de-duplicate by value (keep first)
        valid_sets[fid] = set(s.index)
        e2_rows.append({'reference_fabric': fid, 'raw_dims': len(t), 'after_zero_drop': int((pd.Series(t) != 0).sum()),
                        'valid_features': len(s)})
    common = set.intersection(*valid_sets.values())  # intersection of the three valid feature sets
    common = sorted(common)
    pd.DataFrame(e2_rows).to_excel(os.path.join(OUT, 'E2_reference_valid_features.xlsx'), index=False)
    print("E2:", e2_rows)
    print(f"E3 common valid features: {len(common)}")

    def domain(n):
        """Domain of a feature from its name suffix (Wavelet / Frequency / Temporal / Static)."""
        if '_wavelet_' in n:
            return 'Wavelet'
        if '_freq_' in n:
            return 'Frequency'
        if '_time_' in n:
            return 'Temporal'
        return 'Static'

    dom_count = pd.Series([domain(c) for c in common]).value_counts()
    print("Domain breakdown of common features:", dom_count.to_dict())

    # ---------- E3 two matrix versions ----------
    legacy = pd.DataFrame({'fabric_id': list(tables.keys())})
    fixed = legacy.copy()
    zero_rows = []
    for n in common:
        lv, fv = [], []
        for fid, t in tables.items():
            lv.append(legacy_resolve(n, t))
            fv.append(fixed_resolve(n, t))
        legacy[n] = lv
        fixed[n] = fv
        nz = int(np.sum(np.abs(np.array(fv)) > 1e-12))
        if np.allclose(np.array(lv), 0):
            zero_rows.append({'feature_name': n, 'domain': domain(n), 'fixed_nonzero_fabrics': nz, 'legacy_status': 'all_zero'})
        elif not np.allclose(np.array(lv), np.array(fv)):
            zero_rows.append({'feature_name': n, 'domain': domain(n), 'fixed_nonzero_fabrics': nz, 'legacy_status': 'partial_mismatch'})

    legacy.to_csv(os.path.join(OUT, 'E3_matrix_84fabrics_legacy.csv'), index=False, encoding='utf-8-sig')
    fixed.to_csv(os.path.join(OUT, 'E3_matrix_84fabrics_fixed.csv'), index=False, encoding='utf-8-sig')
    zd = pd.DataFrame(zero_rows)
    zd.to_excel(os.path.join(OUT, 'E3_legacy_resolution_defects.xlsx'), index=False)
    print(f"Features with legacy resolution defects: {len(zd)}")
    print(zd.groupby(['domain', 'legacy_status']).size().to_string())

    # ---------- E4 cleaning and normalisation ----------
    # Min-Max normalisation takes the min/max of each set itself (the held-out set uses its own
    # extremes); the manuscript reports z-score standardisation inside each training fold.
    # Note: 04_model_eval.py reads the *_raw.csv files below; the normalised files are archived for reference only.
    for tag, mat in [('legacy', legacy), ('fixed', fixed)]:
        tr = mat[mat['fabric_id'].str.startswith('B')].reset_index(drop=True)  # 63 training fabrics
        va = mat[mat['fabric_id'].str.startswith('C')].reset_index(drop=True)  # 21 held-out fabrics
        tr_c, drop_tr = clean_table(tr)
        va_c, _ = clean_table(va)
        # the held-out set keeps only the columns retained for the training set, so both sides match
        cols = [c for c in tr_c.columns if c != 'fabric_id']
        va_c = va[['fabric_id'] + [c for c in cols if c in va.columns]]
        tr_c.to_csv(os.path.join(OUT, f'E4_train63_{tag}_raw.csv'), index=False, encoding='utf-8-sig')
        va_c.to_csv(os.path.join(OUT, f'E4_val21_{tag}_raw.csv'), index=False, encoding='utf-8-sig')
        pd.DataFrame([{'feature': k, 'drop_reason': v} for k, v in drop_tr.items()]).to_excel(
            os.path.join(OUT, f'E4_train_dropped_{tag}.xlsx'), index=False)
        print(f"\n{tag}: train 63x{len(cols)}, held-out 21x{len(va_c.columns) - 1}, dropped {len(drop_tr)} columns")

        def mm(d):
            """Column-wise Min-Max normalisation (extremes taken from the table itself)."""
            out = d.copy()
            for c in cols:
                if c in out.columns:
                    lo, hi = out[c].min(), out[c].max()
                    out[c] = (out[c] - lo) / (hi - lo) if hi > lo else out[c]
            return out
        tr_n, va_n = mm(tr_c), mm(va_c)
        tr_n.to_csv(os.path.join(OUT, f'E4_train63_{tag}_normalized.csv'), index=False, encoding='utf-8-sig')
        va_n.to_csv(os.path.join(OUT, f'E4_val21_{tag}_normalized.csv'), index=False, encoding='utf-8-sig')

    # ---------- optional cross-check against the reference table ----------
    ref_path = os.path.join(ROOT, "data", "reference", "cleaned_63_fabrics.xlsx")
    if os.path.exists(ref_path):
        ref = pd.read_excel(ref_path)
        for tag in ['legacy', 'fixed']:
            mine = pd.read_csv(os.path.join(OUT, f'E4_train63_{tag}_raw.csv'))
            both = set(ref.columns) & set(mine.columns)
            print(f"\nComparison with reference (cleaned_63_fabrics.xlsx), variant {tag}: "
                  f"reference {ref.shape[1] - 1} cols, current {mine.shape[1] - 1} cols, "
                  f"overlapping names {len(both)}")

    with open(os.path.join(LOG, 'E2_E4_feature_log.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Fabrics: {len(tables)}, raw features per fabric: {len(next(iter(tables.values())))}\n")
        f.write(f"Common valid features: {len(common)}; {dom_count.to_dict()}\n")
        f.write(f"Features zeroed or mis-resolved by the legacy parser: {len(zd)}\n")
        f.write(zd.groupby(['domain', 'legacy_status']).size().to_string())


if __name__ == '__main__':
    main()
