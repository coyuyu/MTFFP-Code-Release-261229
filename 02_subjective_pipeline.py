# -*- coding: utf-8 -*-
"""
Steps S1-S4: reconstruction of the subjective rating data.

S1  Aggregate the raw ratings of 10 raters on 7 perceptual attributes into a fabric x rater matrix.
S2  Reliability analysis: Cronbach's alpha, corrected item-total correlation, alpha-if-deleted,
    ICC(2,1) / ICC(2,k), Kendall's W.
S3  Drop inconsistent raters based on the reliability diagnostics and recompute the per-fabric mean and SD.
S4  Split by series (B / C) into a training set (63 fabrics) and a held-out set (21 fabrics).

Expected input layout (see README.md):
    data/subjective_raw/  raw rating sheet of each rater
Output:
    output/subjective/    result tables; output/logs/  run log
"""
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Public-release configuration
# Place your own data under ./data/ following the layout in README.md;
# all generated results are written under ./output/.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

SRC = os.path.join(ROOT, "data", "subjective_raw")   # raw rating sheet of each rater
OUT = os.path.join(ROOT, "output", "subjective")
LOG = os.path.join(ROOT, "output", "logs")

DIMS = ['Softness', 'Drapability', 'Fluidity', 'Comfort', 'Breathability', 'Smoothness', 'Elasticity']
# The seven attribute columns are read from column 3 onwards, in the order given by DIMS.
# 'Elasticity' in this script corresponds to 'elastic recovery' in the manuscript.
# Scale direction: all 7 attributes are scored 1-7, a higher score denoting the less preferred pole
# (stiffer / less drape / heavier / more prickly / less breathable / rougher / slower recovery).
# The model may reverse the sign so that a higher score means better performance; this pipeline
# keeps the original direction used in the reported analysis, as stated in the manuscript.


def load_raters():
    """Read all rater xlsx files into a long table: zone, fabric_no, the 7 attributes, rater, fabric_id."""
    files = sorted([f for f in os.listdir(SRC) if f.endswith('.xlsx') and not f.startswith('~')])
    files = [f for f in files if re.match(r'\d+-', f)]  # only rating sheets named like 1-xxx.xlsx
    frames = []
    for f in files:
        d = pd.read_excel(os.path.join(SRC, f))
        cols = list(d.columns)
        if len(cols) < 9:
            print(f"Skipping {f}: too few columns ({len(cols)})")
            continue
        part, num = cols[0], cols[1]  # column 1 = zone (B1..), column 2 = fabric number
        sub = pd.DataFrame({
            'zone': d[part].astype(str).str.strip(),
            'fabric_no': pd.to_numeric(d[num], errors='coerce'),
        })
        for i, dim in enumerate(DIMS):
            sub[dim] = pd.to_numeric(d[cols[2 + i]], errors='coerce')
        sub['rater'] = f.replace('.xlsx', '')  # rater ID taken from the file name
        frames.append(sub)
    df = pd.concat(frames, ignore_index=True)
    df['fabric_id'] = df['zone'] + '-' + df['fabric_no'].astype('Int64').astype(str)
    return df


def cronbach_alpha(X):
    """Cronbach's alpha. X has shape n_subjects x k_raters."""
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    if k < 2:
        return np.nan
    item_var = X.var(axis=0, ddof=1).sum()
    total_var = X.sum(axis=1).var(ddof=1)
    if total_var <= 0:
        return np.nan
    return k / (k - 1) * (1 - item_var / total_var)


def icc_two_way(X):
    """Two-way random effects, absolute agreement: returns ICC(2,1) and ICC(2,k).

    MSR = mean square for rows (fabrics), MSC = mean square for columns (raters),
    MSE = residual mean square; ICC(2,k) = (MSR - MSE) / (MSR + (MSC - MSE) / n).
    ICC(2,1) = (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n);
    """
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    gm = X.mean()
    ms_r = k * ((X.mean(axis=1) - gm) ** 2).sum() / (n - 1)   # mean square for rows (fabrics)
    ms_c = n * ((X.mean(axis=0) - gm) ** 2).sum() / (k - 1)   # mean square for columns (raters)
    ss_e = ((X - gm) ** 2).sum() - k * ((X.mean(axis=1) - gm) ** 2).sum() - n * ((X.mean(axis=0) - gm) ** 2).sum()
    ms_e = ss_e / ((n - 1) * (k - 1))                          # residual mean square
    denom1 = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    icc_1 = (ms_r - ms_e) / denom1 if denom1 > 0 else np.nan
    denom_k = ms_r + (ms_c - ms_e) / n
    icc_k = (ms_r - ms_e) / denom_k if denom_k > 0 else np.nan
    return icc_1, icc_k


def kendall_w(X):
    """Kendall's W with tie correction; returns W, the chi-square statistic and the p value."""
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    ranks = np.apply_along_axis(stats.rankdata, 0, X)  # rank the fabrics within each rater (column)
    R = ranks.sum(axis=1)
    S = ((R - R.mean()) ** 2).sum()
    tie = 0.0
    for j in range(k):
        _, cnt = np.unique(X[:, j], return_counts=True)
        tie += (cnt ** 3 - cnt).sum()
    W = 12 * S / (k ** 2 * (n ** 3 - n) - k * tie) if (k ** 2 * (n ** 3 - n) - k * tie) != 0 else np.nan
    chi2 = k * (n - 1) * W
    p = 1 - stats.chi2.cdf(chi2, n - 1)
    return W, chi2, p


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOG, exist_ok=True)
    long = load_raters()

    # keep only fabrics that have an image sequence: B1-B7 no. 1-9 and C1-C7 no. 1-3 (84 fabrics)
    def valid(row):
        z, num = row['zone'], row['fabric_no']
        if not isinstance(num, (int, np.integer)):
            return False
        if z.startswith('B') and 1 <= num <= 9:
            return True
        if z.startswith('C') and 1 <= num <= 3:
            return True
        return False
    long = long[long.apply(valid, axis=1)]
    long.to_csv(os.path.join(OUT, 'S1_ratings_long.csv'), index=False, encoding='utf-8-sig')

    fabrics = sorted(long['fabric_id'].unique(), key=lambda s: (s[0], int(s.split('-')[0][1:]), int(s.split('-')[1])))
    raters = sorted(long['rater'].unique())
    print(f"Raters: {len(raters)}, fabrics: {len(fabrics)}")

    # ---------- S2 reliability (computed over all raters) ----------
    # alpha and ICC are computed over all raters and are reported as the inter-rater
    # reliability of the final label matrix in the manuscript.
    rel_rows, item_rows = [], []
    wide = {}
    for dim in DIMS:
        piv = long.pivot_table(index='fabric_id', columns='rater', values=dim, aggfunc='mean').reindex(fabrics)
        wide[dim] = piv
        piv.to_excel(os.path.join(OUT, f"S1_attribute_{dim}.xlsx"))
        X = piv.dropna(how='any').values
        alpha = cronbach_alpha(X)
        icc1, icck = icc_two_way(X)
        W, chi2, p = kendall_w(X)
        rel_rows.append({'attribute': dim, 'n_raters': X.shape[1], 'n_fabrics': X.shape[0],
                         'Cronbach_alpha': round(float(alpha), 4), 'ICC_2_1': round(float(icc1), 4),
                         'ICC_2_k': round(float(icck), 4), 'Kendall_W': round(float(W), 4),
                         'chi2': round(float(chi2), 2), 'p': float(p),
                         'Kaiser': 'excellent' if alpha >= .9 else 'good' if alpha >= .8 else 'acceptable' if alpha >= .7 else 'questionable'})
        for j, r in enumerate(piv.columns):
            rest = np.delete(X, j, axis=1)  # drop the current rater
            item_total = np.corrcoef(X[:, j], rest.sum(axis=1))[0, 1]
            item_rows.append({'attribute': dim, 'rater': r,
                              'corrected_item_total': round(float(item_total), 4),
                              'alpha_if_deleted': round(float(cronbach_alpha(rest)), 4),
                              'alpha_change': round(float(cronbach_alpha(rest) - alpha), 4)})

    rel = pd.DataFrame(rel_rows)
    item = pd.DataFrame(item_rows)
    rel.to_excel(os.path.join(OUT, 'S2_reliability_summary.xlsx'), index=False)
    item.to_excel(os.path.join(OUT, 'S2_item_total_analysis.xlsx'), index=False)
    print(rel.to_string(index=False))

    # ---------- S3 exclusion of inconsistent raters ----------
    # Reproducible rule: for a given attribute, a rater is excluded when the corrected
    # item-total correlation is < 0.30 and deleting the rater raises alpha by > 0.02.
    drop_rows = []
    cleaned_means = {}
    for dim in DIMS:
        sub = item[item['attribute'] == dim]
        bad = sub[(sub['corrected_item_total'] < 0.30) & (sub['alpha_change'] > 0.02)]['rater'].tolist()
        piv = wide[dim]
        kept = [c for c in piv.columns if c not in bad]
        mean = piv[kept].mean(axis=1)
        sd = piv[kept].std(axis=1)
        cleaned_means[dim] = pd.DataFrame({'mean': mean, 'std': sd, 'n_raters': len(kept)})
        drop_rows.append({'attribute': dim, 'excluded_raters': ', '.join(bad) if bad else 'none',
                          'n_excluded': len(bad), 'n_retained': len(kept),
                          'mean_range': f"{mean.min():.2f}-{mean.max():.2f}",
                          'mean_std': round(float(sd.mean()), 3)})
    drops = pd.DataFrame(drop_rows)
    drops.to_excel(os.path.join(OUT, 'S3_rater_exclusion.xlsx'), index=False)
    print(drops.to_string(index=False))

    # ---------- S4 fabric means and train / held-out split ----------
    merged = pd.DataFrame(index=fabrics)
    for dim in DIMS:
        merged[dim] = cleaned_means[dim]['mean']
    merged.index.name = 'fabric_id'
    merged = merged.reset_index()
    merged['split'] = np.where(merged['fabric_id'].str.startswith('B'), 'train', 'val')  # B series = train (63), C series = held-out (21)
    merged.to_excel(os.path.join(OUT, 'S4_all_fabric_means.xlsx'), index=False)
    merged[merged['split'] == 'train'].drop(columns='split').to_excel(
        os.path.join(OUT, 'S4_means_train63.xlsx'), index=False)
    merged[merged['split'] == 'val'].drop(columns='split').to_excel(
        os.path.join(OUT, 'S4_means_val21.xlsx'), index=False)
    print(f"\nTrain: {(merged['split'] == 'train').sum()}, held-out: {(merged['split'] == 'val').sum()}")

    # ---------- optional cross-check against the reference tables (skipped if absent) ----------
    check_rows = []
    for tag, ref_path in [('train63', os.path.join(ROOT, "data", "reference", "subjective_mean_train.xlsx")),
                          ('val21', os.path.join(ROOT, "data", "reference", "subjective_mean_val.xlsx"))]:
        if not os.path.exists(ref_path):
            continue
        ref = pd.read_excel(ref_path)
        sub = merged[merged['split'] == ('train' if 'train' in tag else 'val')]
        m = sub.merge(ref, on='fabric_id', suffixes=('_rebuilt', '_ref'))
        for dim in DIMS:
            ca, cb = f'{dim}_rebuilt', f'{dim}_ref'
            if ca not in m.columns or cb not in m.columns:
                continue
            a, b = m[ca].astype(float), m[cb].astype(float)
            check_rows.append({'split': tag, 'attribute': dim, 'n': len(m),
                               'Pearson_r': round(float(np.corrcoef(a, b)[0, 1]), 4),
                               'MAE': round(float(np.mean(np.abs(a - b))), 3),
                               'max_abs_diff': round(float(np.max(np.abs(a - b))), 3)})
    if check_rows:
        chk = pd.DataFrame(check_rows)
        chk.to_excel(os.path.join(OUT, 'S5_reconstruction_check.xlsx'), index=False)
        print("\nRebuilt vs reference:")
        print(chk.to_string(index=False))

    with open(os.path.join(LOG, 'S1_S4_subjective_log.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Raters ({len(raters)}): {', '.join(raters)}\n")
        f.write(f"Fabrics: {len(fabrics)}\n\n")
        f.write(rel.to_string(index=False) + "\n\n" + drops.to_string(index=False))


if __name__ == '__main__':
    main()
