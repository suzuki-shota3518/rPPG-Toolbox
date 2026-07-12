"""Convert rPPG Toolbox test output pickles into LLM-friendly JSON.

The source pickle is expected to have this structure:

    {
        "predictions": {trial_id: {chunk_index: torch.Tensor}},
        "labels": {trial_id: {chunk_index: torch.Tensor}},
        "label_type": str,
        "fs": int,
    }

This script flattens the per-chunk tensors into per-trial time series and writes
one JSON document with lightweight summaries that are easier to send to an LLM.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.signal import butter, find_peaks, filtfilt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.post_process import _calculate_fft_hr, _detrend


def _tensor_to_list(value: Any) -> List[float]:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().reshape(-1).tolist()
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [float(value)]


def _flatten_trial_chunks(chunk_dict: Dict[Any, Any]) -> List[float]:
    flattened: List[float] = []
    for chunk_index in sorted(chunk_dict.keys()):
        flattened.extend(_tensor_to_list(chunk_dict[chunk_index]))
    return flattened


def _build_series_summary(series: List[float]) -> Dict[str, Any]:
    array = np.asarray(series, dtype=np.float64)
    if array.size == 0:
        return {
            "length": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "start": [],
            "end": [],
        }

    preview = min(10, array.size)
    return {
        "length": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
        "start": array[:preview].tolist(),
        "end": array[-preview:].tolist(),
    }


def _prepare_signal(signal: np.ndarray, fs: int, diff_flag: bool) -> np.ndarray:
    if diff_flag:
        prepared = _detrend(np.cumsum(signal), 100)
    else:
        prepared = _detrend(signal, 100)

    bandpass_b, bandpass_a = butter(1, [0.6 / fs * 2, 3.3 / fs * 2], btype="bandpass")
    return filtfilt(bandpass_b, bandpass_a, np.double(prepared))


def _compute_hrv_metrics(signal: np.ndarray, fs: int) -> Dict[str, Any]:
    peaks, _ = find_peaks(signal)
    peak_count = int(len(peaks))

    metrics: Dict[str, Any] = {
        "peak_count": peak_count,
        "mean_rr_ms": None,
        "sdnn_ms": None,
        "rmssd_ms": None,
        "pnn50_pct": None,
    }

    if peak_count < 2:
        metrics["status"] = "insufficient_peaks"
        return metrics

    rr_intervals_ms = np.diff(peaks) / fs * 1000.0
    metrics["mean_rr_ms"] = float(np.mean(rr_intervals_ms))
    metrics["sdnn_ms"] = float(np.std(rr_intervals_ms, ddof=1)) if rr_intervals_ms.size > 1 else 0.0

    successive_diff = np.diff(rr_intervals_ms)
    metrics["rmssd_ms"] = float(np.sqrt(np.mean(np.square(successive_diff)))) if successive_diff.size else 0.0
    metrics["pnn50_pct"] = float(np.mean(np.abs(successive_diff) > 50.0) * 100.0) if successive_diff.size else 0.0
    metrics["status"] = "ok"
    return metrics


def _build_window_features(
    prediction_series: List[float],
    fs: int,
    diff_flag: bool,
) -> Dict[str, Any]:
    prediction_array = np.asarray(prediction_series, dtype=np.float64)

    feature: Dict[str, Any] = {
        "signal_length": int(prediction_array.size),
        "prediction_signal_mean": float(prediction_array.mean()) if prediction_array.size else None,
        "prediction_signal_std": float(prediction_array.std()) if prediction_array.size else None,
        "predicted_heart_rate_bpm": None,
        "predicted_hrv": None,
    }

    if prediction_array.size < 9:
        feature["status"] = "too_short"
        return feature

    try:
        prepared_prediction = _prepare_signal(prediction_array, fs=fs, diff_flag=diff_flag)
        feature["predicted_hrv"] = _compute_hrv_metrics(prepared_prediction, fs=fs)

        feature["predicted_heart_rate_bpm"] = float(_calculate_fft_hr(prepared_prediction, fs=fs))
        feature["status"] = "ok"
    except Exception as exc:  # pragma: no cover - defensive, keep conversion robust.
        feature["status"] = "failed"
        feature["error_message"] = str(exc)

    return feature


def convert_pickle_to_json(input_path: Path, output_path: Path) -> Dict[str, Any]:
    with input_path.open("rb") as handle:
        data = pickle.load(handle)

    predictions = data["predictions"]

    windows: List[Dict[str, Any]] = []
    global_window_index = 0
    for trial_id in sorted(predictions.keys()):
        trial_predictions = predictions[trial_id]

        prediction_series = _flatten_trial_chunks(trial_predictions)
        for chunk_index in sorted(trial_predictions.keys()):
            chunk_prediction = _tensor_to_list(trial_predictions[chunk_index])
            windows.append(
                {
                    "window_index": global_window_index,
                    "start_frame": int(chunk_index) * len(chunk_prediction),
                    "end_frame": int(chunk_index) * len(chunk_prediction) + len(chunk_prediction) - 1,
                    "features": _build_window_features(
                        chunk_prediction,
                        fs=int(data.get("fs")),
                        diff_flag=data.get("label_type") == "DiffNormalized",
                    ),
                }
            )
            global_window_index += 1

    output = {
        "schema_version": "1.0",
        "source": {
            "input_file": input_path.name,
            "fs_hz": int(data.get("fs")),
        },
        "windows": windows,
        "notes": [
            "This file preserves prediction-only signal summaries and derived features.",
            "It does not estimate clinical health status by itself.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an rPPG Toolbox test-output pickle into JSON."
    )
    parser.add_argument("input", type=Path, help="Path to the _outputs.pickle file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path to the output JSON file. Defaults to <input>.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output if args.output is not None else args.input.with_suffix(".json")
    convert_pickle_to_json(args.input, output_path)
    print(f"Wrote JSON to: {output_path}")


if __name__ == "__main__":
    main()