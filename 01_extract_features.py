# -*- coding: utf-8 -*-
"""
Step E1: per-fabric, per-frame visual feature extraction.

Pipeline:
  1) For every frame of each fabric (frames 11-30 only, 20 frames, to avoid the fan start-up
     transient), compute 22 static descriptors (9 colour histogram + 3 LBP + 4 GLCM + 6 geometric).
  2) From the 20-frame series of each static descriptor, derive:
       - 12 summary statistics (max/min/mean/median/std/range/q1/q3/iqr/diff_mean/diff_max/diff_std)
       - 10 temporal statistics (time_*)
       - 8 frequency statistics (freq_*)
       - 9 wavelet statistics (wavelet_*)
  3) Each record is written to
       output/features_per_fabric/features_<fabric_id>.xlsx
       sheet name 'feature_stats', two columns: feature_name, value

Expected input layout (see README.md):
    data/roi_masks/<zone>/<fabric_id>/<frame>.jpg|png
    where zone is B1..B7 / C1..C7 and fabric_id is B1-1..B7-9 or C1-1..C7-3.
"""
import os
import time
import traceback
import numpy as np
import pandas as pd
import cv2
from skimage.feature import local_binary_pattern
import mahotas
from scipy import signal
from scipy.fft import fft
from scipy.stats import skew, kurtosis
import pywt
import warnings

# ---------------------------------------------------------------------------
# Public-release configuration
# Place your own data under ./data/ following the layout in README.md;
# all generated results are written under ./output/.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

warnings.filterwarnings('ignore')  # suppress library-level warnings (messages only, no effect on the values)

BASE = os.path.join(ROOT, "data", "roi_masks")   # ROI / segmented fabric frames (30 frames per fabric)
OUT = os.path.join(ROOT, "output", "features_per_fabric")
LOG = os.path.join(ROOT, "output", "logs")
FRAME_SLICE = (10, 30)  # frames 11-30 (0-based slice [10:30]), 20 frames


# ---------------- Static descriptors ----------------
def color_histogram(image):
    """Per-channel 256-bin HSV histogram; returns the flattened H, S and V arrays."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0], None, [256], [0, 256])
    s = cv2.calcHist([hsv], [1], None, [256], [0, 256])
    v = cv2.calcHist([hsv], [2], None, [256], [0, 256])
    return h.flatten(), s.flatten(), v.flatten()


def lbp_features(image):
    """8-neighbour uniform LBP (radius 1); normalised histogram over the 10 bins 0-9."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype('float')
    if hist.sum() != 0:
        hist /= hist.sum()
    return hist


def glcm_features(image):
    """GLCM descriptors averaged over the four directions.

    mahotas.features.haralick returns an (n_directions, 13) matrix whose columns follow
    the standard order: 0 ASM (angular second moment, i.e. energy), 1 Contrast,
    2 Correlation, 3 Variance, 4 IDM (inverse difference moment, i.e. homogeneity), ...
    This function reads columns 0, 1, 4 and 3 and names them Contrast, Correlation,
    Energy and Homogeneity, respectively. The naming follows the original analysis
    script and is kept unchanged so that the published descriptor names and values
    can be reproduced exactly.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glcm = mahotas.features.haralick(gray)
    return glcm[:, 0].mean(), glcm[:, 1].mean(), glcm[:, 4].mean(), glcm[:, 3].mean()


def geometric_features(image):
    """Geometric descriptors: OTSU binarisation of the ROI image, external contours, 6 shape measures.

    Returns: area, perimeter, circularity, aspect ratio, solidity, convexity.
    Area, perimeter and convexity sum over all external contours; solidity uses contours[0] only.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return dict(area=0.0, perimeter=0.0, circularity=0.0, aspect_ratio=0.0, solidity=0.0, convexity=0.0)

    total_area = 0.0
    total_perimeter = 0.0
    min_x = min_y = float('inf')
    max_x = max_y = float('-inf')
    for cnt in contours:
        total_area += cv2.contourArea(cnt)
        total_perimeter += cv2.arcLength(cnt, True)
        x, y, w, h = cv2.boundingRect(cnt)
        min_x, min_y = min(min_x, x), min(min_y, y)
        max_x, max_y = max(max_x, x + w), max(max_y, y + h)

    width, height = max_x - min_x, max_y - min_y
    hull = cv2.convexHull(contours[0])
    hull_area = cv2.contourArea(hull)
    return dict(
        area=float(total_area),
        perimeter=float(total_perimeter),
        circularity=float(4 * np.pi * total_area / (total_perimeter ** 2)) if total_perimeter > 0 else 0.0,
        aspect_ratio=float(width) / height if height != 0 else 0.0,
        solidity=float(cv2.contourArea(contours[0]) / hull_area) if hull_area > 0 else 0.0,
        convexity=float(total_area / hull_area) if hull_area > 0 else 0.0,
    )


def extract_static(image):
    """Compute all 22 static descriptors on one frame; returns {name: value}."""
    h, s, v = color_histogram(image)
    f = {
        'CHH_Sum': np.sum(h), 'CHH_Mean': np.mean(h), 'CHH_Median': np.median(h),
        'CSH_Sum': np.sum(s), 'CSH_Mean': np.mean(s), 'CSH_Median': np.median(s),
        'CVH_Sum': np.sum(v), 'CVH_Mean': np.mean(v), 'CVH_Median': np.median(v),
    }
    lbp = lbp_features(image)
    f.update({'LBP_Sum': np.sum(lbp), 'LBP_Mean': np.mean(lbp), 'LBP_Median': np.median(lbp)})
    c, co, e, ho = glcm_features(image)
    f.update({'GLCM_Contrast': c, 'GLCM_Correlation': co, 'GLCM_Energy': e, 'GLCM_Homogeneity': ho})
    f.update(geometric_features(image))
    return {k: float(x) for k, x in f.items()}


# ---------------- Derived temporal / frequency / wavelet descriptors ----------------
def time_stats(x):
    """10 temporal statistics of a 20-frame series (time_*)."""
    x = np.asarray(x, dtype=np.float64)
    peaks, _ = signal.find_peaks(x)
    ac = np.correlate(x, x, mode='full')
    return {
        'time_mean': float(np.mean(x)), 'time_std': float(np.std(x)),
        'time_skewness': float(skew(x)), 'time_kurtosis': float(kurtosis(x)),
        'time_range': float(np.max(x) - np.min(x)),
        'time_peak_count': float(len(peaks)),
        'time_peak_mean': float(np.mean(x[peaks])) if len(peaks) else 0.0,
        'time_zero_crossings': float(np.sum(np.diff(np.signbit(x)))),
        'time_autocorr_max': float(np.max(ac)),
        'time_autocorr_mean': float(np.mean(ac)),
    }


def freq_stats(x):
    """8 frequency statistics of a 20-frame series (freq_*): spectral energy and entropy, dominant frequency, centroid, 4 sub-band energies."""
    x = np.asarray(x, dtype=np.float64)
    fv = np.abs(fft(x))
    fr = np.fft.fftfreq(len(x))
    m = fr > 0  # keep positive frequencies only
    fv, fr = fv[m], fr[m]
    tot = np.sum(fv) + 1e-10
    out = {
        'freq_spectral_energy': float(np.sum(fv ** 2)),
        'freq_spectral_entropy': float(-np.sum((fv / tot) * np.log2(fv / tot + 1e-10))),
        'freq_dominant_freq': float(fr[np.argmax(fv)]) if fr.size else 0.0,
        'freq_spectral_centroid': float(np.sum(fr * fv) / tot),
    }
    n_bands = 4  # split into 4 equal sub-bands
    bs = len(fv) // n_bands
    for i in range(n_bands):
        a = i * bs
        b = (i + 1) * bs if i < n_bands - 1 else len(fv)
        out[f'freq_band_energy_{i + 1}'] = float(np.sum(fv[a:b] ** 2))
    return out


def wavelet_stats(x):
    """9 wavelet statistics of a 20-frame series (wavelet_*): db4, 3-level decomposition.

    pywt.wavedec(x, 'db4', level=3) returns [cA3, cD3, cD2, cD1]; the coefficients are
    numbered level_0..level_3 in that returned order (level_0 = approximation cA3, the
    rest = detail coefficients). Energies, energy ratios and the Shannon entropy of the ratios are computed.
    """
    x = np.asarray(x, dtype=np.float64)
    try:
        coeffs = pywt.wavedec(x, 'db4', level=3)
    except Exception:
        return {}
    energies = [float(np.sum(c ** 2)) for c in coeffs]
    total = float(np.sum(energies)) + 1e-10
    out = {}
    for i, en in enumerate(energies):
        out[f'wavelet_energy_level_{i}'] = float(en)
        out[f'wavelet_energy_ratio_{i}'] = float(en / total)
    ent = 0.0
    for en in energies:
        if en > 0:
            p = en / total
            ent -= p * np.log2(p + 1e-10)
    out['wavelet_entropy'] = float(ent)
    return out


def stats_12(x):
    """12 summary statistics of a series (no prefix), including mean, max and std of the first differences."""
    x = np.asarray(x, dtype=np.float64)
    d = np.diff(x) if x.size > 1 else np.array([0.0])
    return {
        'max': float(np.max(x)), 'min': float(np.min(x)), 'mean': float(np.mean(x)),
        'median': float(np.median(x)), 'std': float(np.std(x)),
        'range': float(np.max(x) - np.min(x)),
        'q1': float(np.percentile(x, 25)), 'q3': float(np.percentile(x, 75)),
        'iqr': float(np.percentile(x, 75) - np.percentile(x, 25)),
        'diff_mean': float(np.mean(np.abs(d))), 'diff_max': float(np.max(np.abs(d))),
        'diff_std': float(np.std(d)),
    }


def process_fabric(folder):
    """Process all frames of one fabric; returns (feature dict, status message)."""
    files = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    if len(files) < 30:
        return None, f"fewer than 30 frames ({len(files)})"
    files = files[FRAME_SLICE[0]:FRAME_SLICE[1]]  # frames 11-30 only

    seqs = {}
    used = 0
    for fn in files:
        p = os.path.join(folder, fn)
        img = cv2.imread(p)
        if img is None or img.size == 0:
            continue
        for k, v in extract_static(img).items():
            seqs.setdefault(k, []).append(v)  # accumulate each descriptor into its 20-frame series
        used += 1
    if used < 10:
        return None, f"fewer than 10 usable frames ({used})"

    rows = {}
    for feat, series in seqs.items():
        for stat, val in stats_12(series).items():
            rows[f'{feat}_{stat}'] = val
        for func in (time_stats, freq_stats, wavelet_stats):
            for stat, val in func(series).items():
                # stat already carries the time_ / freq_ / wavelet_ prefix
                rows[f'{feat}_{stat}'] = val
    return rows, f"{used} frames"


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOG, exist_ok=True)
    # 84 fabric IDs: B1-1..B7-9 (63 fabrics) + C1-1..C7-3 (21 fabrics)
    ids = []
    for z in range(1, 8):
        for i in range(1, 10):
            ids.append((f"B{z}", f"B{z}-{i}"))
        for i in range(1, 4):
            ids.append((f"C{z}", f"C{z}-{i}"))

    log = []
    t0 = time.time()
    for n, (zone, fid) in enumerate(ids, 1):
        folder = os.path.join(BASE, zone, fid)
        out_path = os.path.join(OUT, f"features_{fid}.xlsx")
        if not os.path.isdir(folder):
            log.append((fid, 'MISSING', 0, 0.0))
            print(f"[{n}/{len(ids)}] {fid} directory not found")
            continue
        if os.path.exists(out_path):
            log.append((fid, 'SKIP', 0, 0.0))  # skip if already computed (resume support)
            continue
        ts = time.time()
        try:
            rows, msg = process_fabric(folder)
            if rows is None:
                log.append((fid, msg, 0, time.time() - ts))
                print(f"[{n}/{len(ids)}] {fid} skipped: {msg}")
                continue
            df = pd.DataFrame({'feature_name': list(rows.keys()), 'value': list(rows.values())})
            df.to_excel(out_path, sheet_name='feature_stats', index=False)
            log.append((fid, msg, len(df), time.time() - ts))
            print(f"[{n}/{len(ids)}] {fid} done, {len(df)} features, {time.time() - ts:.1f}s")
        except Exception as e:
            log.append((fid, f"ERROR:{e}", 0, time.time() - ts))
            print(f"[{n}/{len(ids)}] {fid} error: {e}")
            traceback.print_exc()

    pd.DataFrame(log, columns=['fabric_id', 'status', 'n_features', 'elapsed_s']).to_csv(
        os.path.join(LOG, 'E1_feature_extraction_log.csv'), index=False, encoding='utf-8-sig')
    print(f"\nAll done, total {(time.time() - t0) / 60:.1f} min")


if __name__ == '__main__':
    main()
