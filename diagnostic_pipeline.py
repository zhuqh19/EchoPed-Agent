"""Dual-view analysis, output generation and per-case result caching."""
from __future__ import annotations

import json
import os
import traceback
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt

from echoped_settings import RESULT_DIR
from sam3_inference import get_model, process_video
from area_length_method import analyze_sequence, calculate_lvef

_DIAGNOSTIC_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _safe_frame_write(path: str, frames: List[np.ndarray], idx_list: List[int]) -> str:
    if not idx_list or not frames:
        return ""
    idx = int(idx_list[0])
    if idx < 0 or idx >= len(frames):
        return ""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, frames[idx])
    return path


def _plot_curve(
    values: List[float],
    ed_idx: List[int],
    es_idx: List[int],
    title: str,
    ylabel: str,
    output_path: str,
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(values, label=ylabel)

    valid_ed = [i for i in ed_idx if 0 <= i < len(values)]
    valid_es = [i for i in es_idx if 0 <= i < len(values)]
    if valid_ed:
        plt.plot(valid_ed, [values[i] for i in valid_ed], "ro", label="ED (Peak)")
    if valid_es:
        plt.plot(valid_es, [values[i] for i in valid_es], "go", label="ES (Valley)")

    plt.title(title)
    plt.xlabel("Frame")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def run_diagnostic_pipeline(video_a4c: str, video_psax: str) -> Dict[str, Any]:
    """Analyze A4C and PSAX videos and return EF, plots, masked videos, and ED/ES frames."""
    print(
        f"\n[Agent] Analyzing echocardiography videos: "
        f"A4C: {os.path.basename(video_a4c)}, PSAX: {os.path.basename(video_psax)} ..."
    )
    result_dir = RESULT_DIR
    os.makedirs(result_dir, exist_ok=True)

    try:
        model = get_model()

        # A4C: extract the long-axis length L
        a4c_base = os.path.splitext(os.path.basename(video_a4c))[0]
        a4c_output_vid = os.path.join(result_dir, f"masked_{a4c_base}.mp4")
        a4c_areas, a4c_lengths, a4c_frames = process_video(
            video_a4c, model, "A4C", output_video_path=a4c_output_vid
        )
        L_ed, L_es, a4c_ed_idx, a4c_es_idx = analyze_sequence(
            a4c_lengths, "A4C Length", return_indices=True
        )

        a4c_ed_frame_path = _safe_frame_write(
            os.path.join(result_dir, f"A4C_ED_{a4c_base}.jpg"), a4c_frames, a4c_ed_idx
        )
        a4c_es_frame_path = _safe_frame_write(
            os.path.join(result_dir, f"A4C_ES_{a4c_base}.jpg"), a4c_frames, a4c_es_idx
        )
        a4c_plot_path = os.path.join(result_dir, f"analysis_A4C_{a4c_base}.png")
        _plot_curve(
            a4c_lengths,
            a4c_ed_idx,
            a4c_es_idx,
            f"A4C Length Curve: {os.path.basename(video_a4c)}",
            "Length",
            a4c_plot_path,
        )

        # PSAX: extract the area A
        psax_base = os.path.splitext(os.path.basename(video_psax))[0]
        psax_output_vid = os.path.join(result_dir, f"masked_{psax_base}.mp4")
        psax_areas, psax_lengths, psax_frames = process_video(
            video_psax, model, "PSAX", output_video_path=psax_output_vid
        )
        A_ed, A_es, psax_ed_idx, psax_es_idx = analyze_sequence(
            psax_areas, "PSAX Area", return_indices=True
        )

        psax_ed_frame_path = _safe_frame_write(
            os.path.join(result_dir, f"PSAX_ED_{psax_base}.jpg"), psax_frames, psax_ed_idx
        )
        psax_es_frame_path = _safe_frame_write(
            os.path.join(result_dir, f"PSAX_ES_{psax_base}.jpg"), psax_frames, psax_es_idx
        )
        psax_plot_path = os.path.join(result_dir, f"analysis_PSAX_{psax_base}.png")
        _plot_curve(
            psax_areas,
            psax_ed_idx,
            psax_es_idx,
            f"PSAX Area Curve: {os.path.basename(video_psax)}",
            "Area",
            psax_plot_path,
        )

        numerical_data = calculate_lvef(A_ed, A_es, L_ed, L_es)

        result: Dict[str, Any] = {
            "status": "success",
            "numerical_data": numerical_data,
            "indices": {
                "A4C_ED": a4c_ed_idx,
                "A4C_ES": a4c_es_idx,
                "PSAX_ED": psax_ed_idx,
                "PSAX_ES": psax_es_idx,
            },
            "plot_paths": {
                "A4C": a4c_plot_path,
                "PSAX": psax_plot_path,
            },
            "video_paths": {
                "A4C": a4c_output_vid,
                "PSAX": psax_output_vid,
            },
            "frame_paths": {
                "A4C_ED": a4c_ed_frame_path,
                "A4C_ES": a4c_es_frame_path,
                "PSAX_ED": psax_ed_frame_path,
                "PSAX_ES": psax_es_frame_path,
            },
        }

        report_path = os.path.join(result_dir, "diagnostic_report.json")
        result["report_path"] = report_path
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"[Agent] EF estimation and dual-view curves completed. Results saved to {result_dir}\n")
        return result

    except Exception as exc:
        print("[Agent] Tool execution failed.")
        traceback.print_exc()
        return {
            "status": "error",
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }


def get_diagnostic_result(video_a4c: str, video_psax: str) -> Dict[str, Any]:
    key = (os.path.abspath(video_a4c), os.path.abspath(video_psax))
    if key not in _DIAGNOSTIC_CACHE:
        _DIAGNOSTIC_CACHE[key] = run_diagnostic_pipeline(video_a4c, video_psax)
    return _DIAGNOSTIC_CACHE[key]
