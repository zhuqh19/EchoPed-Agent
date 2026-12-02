"""Geometry, cardiac-cycle analysis and 5/6 area-length LVEF estimation."""
from __future__ import annotations

from typing import Any, Dict, List
import cv2
import numpy as np
import scipy.signal


def get_major_axis_length(mask: np.ndarray) -> float:
    """Compute the major-axis length of an ellipse fitted to the mask."""
    if np.sum(mask) == 0:
        return 0.0

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        _x, _y, w, h = cv2.boundingRect(cnt)
        return float(max(w, h))

    (_x, _y), (_minor_axis, major_axis), _angle = cv2.fitEllipse(cnt)
    return float(major_axis)


def analyze_sequence(values: List[float], name: str = "Metric", return_indices: bool = False):
    """
    Analyze an area or length sequence to identify ED peaks and ES valleys.
    If return_indices=True, return mean_ed, mean_es, ed_idx_list, es_idx_list.
    """
    values_np = np.asarray(values, dtype=float)

    if len(values_np) == 0:
        if return_indices:
            return 0.0, 0.0, [], []
        return 0.0, 0.0

    if len(values_np) < 5:
        ed_idx = int(np.argmax(values_np))
        es_idx = int(np.argmin(values_np))
        if return_indices:
            return float(values_np[ed_idx]), float(values_np[es_idx]), [ed_idx], [es_idx]
        return float(values_np[ed_idx]), float(values_np[es_idx])

    # Savitzky-Golay smoothing requires an odd window and polyorder < window_length.
    window_length = min(17, len(values_np) if len(values_np) % 2 != 0 else len(values_np) - 1)
    if window_length < 5:
        window_length = 5 if len(values_np) >= 5 else len(values_np) | 1
    polyorder = min(3, window_length - 1)
    smooth_values = scipy.signal.savgol_filter(values_np, window_length, polyorder)

    val_range = float(np.max(smooth_values) - np.min(smooth_values))
    prominence = max(val_range * 0.10, 1e-6)

    peaks, _ = scipy.signal.find_peaks(smooth_values, distance=8, prominence=prominence)
    valleys, _ = scipy.signal.find_peaks(-smooth_values, distance=8, prominence=prominence)

    matched_ed_vals: List[float] = []
    matched_es_vals: List[float] = []
    matched_ed_idx: List[int] = []
    matched_es_idx: List[int] = []

    for p in peaks:
        candidates = valleys[valleys > p]
        if len(candidates) == 0:
            continue
        v = candidates[0]
        intermediate_peaks = peaks[(peaks > p) & (peaks < v)]
        if len(intermediate_peaks) == 0:
            matched_ed_vals.append(float(smooth_values[p]))
            matched_es_vals.append(float(smooth_values[v]))
            matched_ed_idx.append(int(p))
            matched_es_idx.append(int(v))

    if matched_ed_vals:
        if return_indices:
            return float(np.mean(matched_ed_vals)), float(np.mean(matched_es_vals)), matched_ed_idx, matched_es_idx
        return float(np.mean(matched_ed_vals)), float(np.mean(matched_es_vals))

    print(f"Warning: No clean cycles found for {name}, using global max/min.")
    ed_idx = int(np.argmax(smooth_values))
    es_idx = int(np.argmin(smooth_values))
    if return_indices:
        return float(smooth_values[ed_idx]), float(smooth_values[es_idx]), [ed_idx], [es_idx]
    return float(smooth_values[ed_idx]), float(smooth_values[es_idx])


def classify_ef(ef: float) -> str:
    if ef >= 55:
        return "Normal (>=55%)"
    if ef >= 50:
        return "Mildly Abnormal (50-55%)"
    return "Severely Abnormal (<50%)"


def calculate_lvef(A_ed: float, A_es: float, L_ed: float, L_es: float) -> Dict[str, Any]:
    """Compute pixel-space volume proxies, raw EF and calibrated EF."""
    # 5/6 Area-Length Method: V = 5/6 * A * L
    V_ed = (5.0 / 6.0) * A_ed * L_ed
    V_es = (5.0 / 6.0) * A_es * L_es
    raw_ef = ((V_ed - V_es) / V_ed * 100.0) if V_ed > 0 else 0.0

    # Linear calibration from the original medical_agent.py.
    calibrated_ef = 0.6465 * raw_ef + 23.2882

    return {
        "EF_percentage": round(calibrated_ef, 2),
        "Raw_EF": round(raw_ef, 2),
        "EDV_pixels": round(V_ed, 2),
        "ESV_pixels": round(V_es, 2),
        "A4C_Length_ED": round(L_ed, 2),
        "A4C_Length_ES": round(L_es, 2),
        "PSAX_Area_ED": round(A_ed, 2),
        "PSAX_Area_ES": round(A_es, 2),
        "clinical_threshold": classify_ef(calibrated_ef),
    }



def main():
    """Run the quantitative pipeline independently of the LLM agents."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Dual-view 5/6 area-length LVEF estimation")
    parser.add_argument("--a4c", required=True, help="Path to the A4C video")
    parser.add_argument("--psax", required=True, help="Path to the PSAX video")
    args = parser.parse_args()

    # Import lazily: the pipeline itself imports the measurement functions above.
    from diagnostic_pipeline import run_diagnostic_pipeline

    result = run_diagnostic_pipeline(args.a4c, args.psax)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
