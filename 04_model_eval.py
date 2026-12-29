# -*- coding: utf-8 -*-
"""
Steps M1-M5: MTFFP modelling and evaluation.

M1  Main protocol: rank descriptors by |Pearson r| on the 63 training fabrics, select the top k
    (k = 1..6) by the training-set fitted R2, then evaluate once on the 21 held-out fabrics.
M2  Strict leave-one-fabric-out CV (LOFO): ranking and fitting are redone inside every training fold.
M3  Uncertainty: 2,000 bootstrap percentile 95% confidence intervals (r, R2, MAE) on the out-of-fold predictions.
M4  Comparison and ablation: Static-only / Static+Temporal / Static+Frequency / all four domains;
    plus PCR, Ridge and the mean baseline.
M5  Feature stability: Jaccard similarity across LOFO folds and selection frequency.

Input (see README.md):
    output/matrix/E4_*.csv, output/subjective/S4_means_*.xlsx
Output:
    output/evaluation/  per-attribute and summary result tables
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Public-release configuration
# Place your own data under ./data/ following the layout in README.md;
# all generated results are written under ./output/.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

BASE = ROOT
FEAT = os.path.join(BASE, 'output', 'matrix')
SUBJ = os.path.join(BASE, 'output', 'subjective')
OUT = os.path.join(BASE, 'output', 'evaluation')
RNG = np.random.default_rng(20261028)  # fixed seed so that bootstrap resampling and fold splits are reproducible

DIMS = ['Softness', 'Drapability', 'Fluidity', 'Comfort', 'Breathability', 'Smoothness', 'Elasticity']
K_MAX = 6  # at most 6 descriptors (fixed six-descriptor budget)


def domain(n):
    """Domain of a feature from its name suffix (Wavelet / Frequency / Temporal / Static)."""
    if '_wavelet_' in n:
        return 'Wavelet'
    if '_freq_' in n:
        return 'Frequency'
    if '_time_' in n:
        return 'Temporal'
    return 'Static'


def fit_ols(X, y, ridge=0.0):
    """OLS (ridge=0) or ridge regression; returns the coefficient vector including the intercept."""
    X1 = np.column_stack([np.ones(len(X)), X])  # add intercept column
    if ridge > 0:
        R = np.eye(X1.shape[1]) * ridge
        R[0, 0] = 0  # do not penalise the intercept
        return np.linalg.solve(X1.T @ X1 + R, X1.T @ y)
    return np.linalg.lstsq(X1, y, rcond=None)[0]


def pred(b, X):
    """Predict on feature matrix X with coefficient vector b."""
    return b[0] + X @ b[1:]


def metrics(y, yp):
    """Regression metrics: Pearson r, R2 (1 - SSE/SST), MSE, MAE."""
    y, yp = np.asarray(y, float), np.asarray(yp, float)
    r = np.corrcoef(y, yp)[0, 1] if np.std(yp) > 1e-12 else 0.0
    sst = np.sum((y - y.mean()) ** 2)
    sse = np.sum((y - yp) ** 2)
    return {'r': float(r), 'r2': float(1 - sse / sst) if sst > 0 else np.nan,
            'mse': float(np.mean((y - yp) ** 2)), 'mae': float(np.mean(np.abs(y - yp)))}


def rank_features(X, y):
    """Return feature indices sorted by descending |Pearson r| with the label."""
    cors = []
    for j in range(X.shape[1]):
        if np.std(X[:, j]) > 0 and np.std(y) > 0:
            c = np.corrcoef(X[:, j], y)[0, 1]
            cors.append(abs(c) if c == c else 0.0)
        else:
            cors.append(0.0)
    return np.argsort(-np.array(cors))


def select_fit(df, feats, y_col, kmax=K_MAX, use_cv=False):
    """Rank by |Pearson r|, then choose k in 1..kmax that maximises the fitted R2 and fit the model.

    Default use_cv=False: k is chosen by the in-sample training R2.
    With use_cv=True: k is chosen by 5-fold cross-validation inside the training fold.
    Returns (list of selected feature names, coefficient vector, k).
    """
    y = df[y_col].values
    X = df[feats].values
    order = rank_features(X, y)
    best = (-9e9, None, None, None)
    for k in range(1, min(kmax, len(order)) + 1):
        idx = order[:k]
        if use_cv:
            n = len(y)
            folds = np.array_split(RNG.permutation(n), 5)
            yp = np.zeros(n)
            for f in folds:
                tr = np.setdiff1d(np.arange(n), f)
                yp[f] = pred(fit_ols(X[tr][:, idx], y[tr]), X[f][:, idx])
            score = 1 - np.sum((y - yp) ** 2) / np.sum((y - y.mean()) ** 2)
        else:
            score = metrics(y, pred(fit_ols(X[:, idx], y), X[:, idx]))['r2']
        if score > best[0]:
            best = (score, idx, fit_ols(X[:, idx], y), k)
    score, idx, beta, k = best
    return [feats[i] for i in idx], beta, k


def bootstrap_ci(y, yp, n_boot=2000, alpha=0.05):
    """Bootstrap resampling of the out-of-fold predictions; returns percentile CIs for r, R2 and MAE."""
    y, yp = np.asarray(y, float), np.asarray(yp, float)
    rs, r2s, maes = [], [], []
    n = len(y)
    for _ in range(n_boot):
        i = RNG.integers(0, n, n)  # sample with replacement
        m = metrics(y[i], yp[i])
        rs.append(m['r']); r2s.append(m['r2']); maes.append(m['mae'])
    q = lambda a: (float(np.percentile(a, 100 * alpha / 2)), float(np.percentile(a, 100 * (1 - alpha / 2))))
    return q(rs), q(r2s), q(maes)


def load(tag='fixed'):
    """Read the feature matrices and subjective labels; returns (train, held-out, feature names, train labels, val labels)."""
    tr = pd.read_csv(os.path.join(FEAT, f'E4_train63_{tag}_raw.csv'))
    va = pd.read_csv(os.path.join(FEAT, f'E4_val21_{tag}_raw.csv'))
    s_tr = pd.read_excel(os.path.join(SUBJ, 'S4_means_train63.xlsx'))
    s_va = pd.read_excel(os.path.join(SUBJ, 'S4_means_val21.xlsx'))
    # optional reference label tables (for comparison with the published results)
    ref_tr = os.path.join(ROOT, "data", "reference", "subjective_mean_train.xlsx")
    ref_va = os.path.join(ROOT, "data", "reference", "subjective_mean_val.xlsx")
    if os.path.exists(ref_tr) and os.path.exists(ref_va):
        tr = tr.merge(pd.read_excel(ref_tr), on='fabric_id', how='left', suffixes=('', '_rebuilt'))
        va = va.merge(pd.read_excel(ref_va), on='fabric_id', how='left', suffixes=('', '_rebuilt'))
    feats = [c for c in tr.columns if c not in ['fabric_id'] + DIMS + [d + '_rebuilt' for d in DIMS]]
    va = va[['fabric_id'] + [c for c in feats if c in va.columns] + [d for d in DIMS if d in va.columns]]
    # missing values: imputed with the training-set median of the column (the held-out set uses the same median)
    for c in feats:
        med = tr[c].median()
        tr[c] = tr[c].fillna(med if med == med else 0.0)
        if c in va.columns:
            va[c] = va[c].fillna(med if med == med else 0.0)
    return tr, va, feats, s_tr, s_va


def m1_m2_m3(tr, va, feats, tag, use_cv=False):
    """M1 training fit + held-out evaluation, M2 strict LOFO, M3 bootstrap CIs, feature stability."""
    rows, val_rows, lofo_rows, ci_rows = [], [], [], []
    for dim in DIMS:
        d = tr.dropna(subset=[dim]).reset_index(drop=True)
        sel, beta, k = select_fit(d, feats, dim, use_cv=use_cv)  # main protocol (select k and fit on the training set)
        yp_in = pred(beta, d[sel].values)
        m_in = metrics(d[dim].values, yp_in)
        dv = va.dropna(subset=[dim] + sel) if all(c in va for c in sel) else va.iloc[0:0]
        m_va = metrics(dv[dim].values, pred(beta, dv[sel].values)) if len(dv) > 2 else {'r': np.nan, 'r2': np.nan, 'mse': np.nan, 'mae': np.nan}
        rows.append({'attribute': dim, 'protocol': f'train_fitted(use_cv={use_cv})',
                     'k': k, 'selected_features': '; '.join(sel),
                     'train_r': round(m_in['r'], 3), 'train_R2': round(m_in['r2'], 3),
                     'train_MSE': round(m_in['mse'], 3), 'train_MAE': round(m_in['mae'], 3)})
        val_rows.append({'attribute': dim, 'n_val': len(dv),
                         'val_r': round(m_va['r'], 3), 'val_R2': round(m_va['r2'], 3),
                         'val_MSE': round(m_va['mse'], 3), 'val_MAE': round(m_va['mae'], 3),
                         'selected_features': '; '.join(sel)})

        # ---- M2: strict leave-one-fabric-out CV (re-rank, re-select k and re-fit in every fold) ----
        n = len(d)
        y = d[dim].values
        yp = np.zeros(n)
        sels = []
        for i in range(n):
            dtr = d.drop(index=i)
            s2, b2, _ = select_fit(dtr.reset_index(drop=True), feats, dim)
            sels.append(tuple(s2))
            yp[i] = pred(b2, d.loc[[i], s2].values)[0]
        m = metrics(y, yp)
        r_ci, r2_ci, mae_ci = bootstrap_ci(y, yp)  # M3
        lofo_rows.append({'attribute': dim, 'n': n,
                          'LOFO_r': round(m['r'], 3), 'LOFO_R2': round(m['r2'], 3),
                          'LOFO_MSE': round(m['mse'], 3), 'LOFO_MAE': round(m['mae'], 3),
                          'optimism_R2': round(m_in['r2'] - m['r2'], 3)})  # training R2 minus out-of-fold R2 (optimism)
        ci_rows.append({'attribute': dim,
                        'r': round(m['r'], 3), 'r_CI': f"[{r_ci[0]:.3f}, {r_ci[1]:.3f}]",
                        'R2': round(m['r2'], 3), 'R2_CI': f"[{r2_ci[0]:.3f}, {r2_ci[1]:.3f}]",
                        'MAE': round(m['mae'], 3), 'MAE_CI': f"[{mae_ci[0]:.3f}, {mae_ci[1]:.3f}]"})
        # feature stability: pairwise Jaccard similarity of the features selected in different folds
        jac = []
        for a in range(len(sels)):
            for b in range(a + 1, len(sels)):
                sa, sb = set(sels[a]), set(sels[b])
                jac.append(len(sa & sb) / len(sa | sb) if sa | sb else 0)
        from collections import Counter
        cnt = Counter([s[0] for s in sels]) if sels and sels[0] else Counter()
        top1, freq1 = (cnt.most_common(1)[0] if cnt else ('-', 0))
        allc = Counter([x for s in sels for x in s])
        lofo_rows[-1].update({'mean_Jaccard': round(float(np.mean(jac)), 3) if jac else np.nan,
                              'most_common_top_feature': top1, 'top_feature_rate': f"{freq1}/{n}",
                              'selected_pool_size': len(allc)})
    pd.DataFrame(rows).to_excel(os.path.join(OUT, f'M1_train_fit_{tag}.xlsx'), index=False)
    pd.DataFrame(val_rows).to_excel(os.path.join(OUT, f'M1_val_performance_{tag}.xlsx'), index=False)
    lf = pd.DataFrame(lofo_rows)
    lf.to_excel(os.path.join(OUT, f'M2_LOFO_cv_{tag}.xlsx'), index=False)
    pd.DataFrame(ci_rows).to_excel(os.path.join(OUT, f'M3_confidence_intervals_{tag}.xlsx'), index=False)
    return lf


def m4_ablation(tr, feats, tag):
    """M4 domain ablation: 8 feature-set combinations, each evaluated by LOFO."""
    sets = {
        'Static_only (SFM)': [f for f in feats if domain(f) == 'Static'],
        'Static+Temporal': [f for f in feats if domain(f) in ('Static', 'Temporal')],
        'Static+Frequency': [f for f in feats if domain(f) in ('Static', 'Frequency')],
        'Static+Wavelet': [f for f in feats if domain(f) in ('Static', 'Wavelet')],
        'All_four_domains (MTFFP)': feats,
        'Temporal_only': [f for f in feats if domain(f) == 'Temporal'],
        'Frequency_only': [f for f in feats if domain(f) == 'Frequency'],
        'Wavelet_only': [f for f in feats if domain(f) == 'Wavelet'],
    }
    rows = []
    for dim in DIMS:
        d = tr.dropna(subset=[dim]).reset_index(drop=True)
        y = d[dim].values
        for name, fs in sets.items():
            if not fs:
                rows.append({'attribute': dim, 'feature_set': name, 'n_feat': 0, 'LOFO_r': np.nan, 'LOFO_R2': np.nan})
                continue
            n = len(d)
            yp = np.zeros(n)
            for i in range(n):
                dtr = d.drop(index=i)
                s2, b2, _ = select_fit(dtr.reset_index(drop=True), fs, dim, kmax=min(K_MAX, len(fs)))
                yp[i] = pred(b2, d.loc[[i], s2].values)[0]
            m = metrics(y, yp)
            rows.append({'attribute': dim, 'feature_set': name, 'n_feat': len(fs),
                         'LOFO_r': round(m['r'], 3), 'LOFO_R2': round(m['r2'], 3), 'LOFO_MAE': round(m['mae'], 3)})
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(OUT, f'M4_domain_ablation_{tag}.xlsx'), index=False)
    return df


def m4_baselines(tr, feats, tag):
    """M4 estimator comparison (same feature matrix, LOFO): MTFFP, PCR(5), Ridge(lambda=10), mean baseline.

    Note: PCR and Ridge standardise the features inside each fold with a z-score (mean/SD taken from
    that fold's training part); the MTFFP branch applies no such standardisation and uses raw features.
    """
    rows = []
    for dim in DIMS:
        d = tr.dropna(subset=[dim]).reset_index(drop=True)
        y = d[dim].values
        n = len(d)
        for model in ['MTFFP', 'PCR5', 'Ridge10', 'mean_baseline']:
            yp = np.zeros(n)
            for i in range(n):
                dtr = d.drop(index=i).reset_index(drop=True)
                Xtr = dtr[feats].values
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
                Xs = (Xtr - mu) / sd
                xs = (d.loc[[i], feats].values - mu) / sd
                if model == 'MTFFP':
                    s2, b2, _ = select_fit(dtr, feats, dim)
                    yp[i] = pred(b2, d.loc[[i], s2].values)[0]
                elif model == 'PCR5':
                    U, S, Vt = np.linalg.svd(np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0),
                                             full_matrices=False)
                    k = min(5, len(S))     # first 5 principal components
                    Z = U[:, :k] * S[:k]
                    bb = fit_ols(Z, dtr[dim].values)
                    yp[i] = pred(bb, (xs @ Vt[:k].T).reshape(1, -1))[0]
                elif model == 'Ridge10':
                    b2 = fit_ols(Xs, dtr[dim].values, ridge=10.0)
                    yp[i] = pred(b2, xs)[0]
                else:
                    yp[i] = dtr[dim].mean()  # training-fold mean baseline
            m = metrics(y, yp)
            rows.append({'attribute': dim, 'model': model,
                         'LOFO_r': round(m['r'], 3), 'LOFO_R2': round(m['r2'], 3), 'LOFO_MAE': round(m['mae'], 3)})
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(OUT, f'M4_estimator_comparison_{tag}.xlsx'), index=False)
    return df


def m5_significance(tr, feats):
    """M5 significance: paired Wilcoxon test on absolute errors, four domains vs Static-only, Holm-corrected."""
    rows = []
    for dim in DIMS:
        d = tr.dropna(subset=[dim]).reset_index(drop=True)
        y = d[dim].values
        n = len(d)
        err = {}
        for name, fs in [('MTFFP', feats), ('SFM', [f for f in feats if domain(f) == 'Static'])]:
            yp = np.zeros(n)
            for i in range(n):
                dtr = d.drop(index=i).reset_index(drop=True)
                s2, b2, _ = select_fit(dtr, fs, dim, kmax=min(K_MAX, len(fs)))
                yp[i] = pred(b2, d.loc[[i], s2].values)[0]
            err[name] = np.abs(y - yp)
        stat, p = stats.wilcoxon(err['MTFFP'], err['SFM'])  # paired Wilcoxon signed-rank test
        rows.append({'attribute': dim,
                     'MAE_MTFFP': round(float(err['MTFFP'].mean()), 3),
                     'MAE_SFM': round(float(err['SFM'].mean()), 3),
                     'MAE_change_pct': round(float((err['MTFFP'].mean() - err['SFM'].mean()) / err['SFM'].mean() * 100), 2),
                     'Wilcoxon_p': float(p)})
    df = pd.DataFrame(rows)
    order = df['Wilcoxon_p'].argsort().values  # Holm step-down correction in ascending p order
    m = len(df)
    adj = np.empty(m)
    running = 0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * df['Wilcoxon_p'].iloc[idx])
        running = max(running, val)
        adj[idx] = running
    df['Holm_adj_p'] = np.round(adj, 4)
    df['significant_Holm_lt_0.05'] = np.where(df['Holm_adj_p'] < 0.05, 'yes', 'no')
    df.to_excel(os.path.join(OUT, 'M5_all_vs_static_significance.xlsx'), index=False)
    return df


def main():
    os.makedirs(OUT, exist_ok=True)
    all_lofo = {}
    for tag in ['legacy', 'fixed']:  # run both matrix versions
        tr, va, feats, s_tr, s_va = load(tag)
        print(f"\n===== {tag}: train 63x{len(feats)}, held-out 21x{len(va.columns) - 1 - len(DIMS)} =====")
        lf = m1_m2_m3(tr, va, feats, tag)
        all_lofo[tag] = lf
        print(lf[['attribute', 'LOFO_r', 'LOFO_R2', 'LOFO_MAE', 'optimism_R2', 'mean_Jaccard']].to_string(index=False))

    tr, va, feats, _, _ = load('fixed')  # fixed version for the main results
    ab = m4_ablation(tr, feats, 'fixed')
    piv = ab.pivot(index='attribute', columns='feature_set', values='LOFO_r')
    print("\n===== Domain ablation (LOFO r) =====")
    print(piv.round(3).to_string())
    bl = m4_baselines(tr, feats, 'fixed')
    print("\n===== Estimator comparison (LOFO r) =====")
    print(bl.pivot(index='attribute', columns='model', values='LOFO_r').round(3).to_string())
    sg = m5_significance(tr, feats)
    print("\n===== All domains vs Static-only =====")
    print(sg.to_string(index=False))

    # legacy vs fixed comparison
    cmp = all_lofo['legacy'][['attribute', 'LOFO_r', 'LOFO_R2']].merge(
        all_lofo['fixed'][['attribute', 'LOFO_r', 'LOFO_R2']], on='attribute', suffixes=('_legacy', '_fixed'))
    cmp.to_excel(os.path.join(OUT, 'M0_legacy_vs_fixed.xlsx'), index=False)
    print("\n===== Legacy vs Fixed =====")
    print(cmp.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
