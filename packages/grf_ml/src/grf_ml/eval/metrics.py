from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq


@dataclass(frozen=True)
class AxisMetrics:
    rmse_bw: float
    rrmse_pct: float
    pearson_r: float
    peak_err_pct: float
    impulse_err_pct: float


def compute_axis_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dt_s: float = 0.01,
) -> AxisMetrics:
    """Computes standardized biomechanical GRF accuracy metrics for a 1D force trace (in BW)."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    rmse = float(np.sqrt(np.mean(np.square(y_true - y_pred))))
    val_range = float(np.max(y_true) - np.min(y_true))
    rrmse_pct = (rmse / max(val_range, 1e-6)) * 100.0

    if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        pearson_r = 0.0
    else:
        pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])

    true_peak = float(np.max(np.abs(y_true)))
    pred_peak = float(np.max(np.abs(y_pred)))
    peak_err_pct = (abs(pred_peak - true_peak) / max(true_peak, 1e-6)) * 100.0

    true_imp = float(np.trapezoid(np.abs(y_true), dx=dt_s))
    pred_imp = float(np.trapezoid(np.abs(y_pred), dx=dt_s))
    impulse_err_pct = (abs(pred_imp - true_imp) / max(true_imp, 1e-6)) * 100.0

    return AxisMetrics(
        rmse_bw=round(rmse, 5),
        rrmse_pct=round(rrmse_pct, 2),
        pearson_r=round(pearson_r, 4),
        peak_err_pct=round(peak_err_pct, 2),
        impulse_err_pct=round(impulse_err_pct, 2),
    )


def evaluate_3d_grf(
    true_3d_bw: np.ndarray,
    pred_3d_bw: np.ndarray,
    dt_s: float = 0.01,
) -> dict[str, AxisMetrics]:
    axes = ["ap_x", "ml_y", "vgrf_z"]
    return {
        name: compute_axis_metrics(true_3d_bw[:, i], pred_3d_bw[:, i], dt_s=dt_s)
        for i, name in enumerate(axes)
    }


def read_trial_metadata(parquet_path: Path) -> dict:
    schema_meta = pq.read_schema(parquet_path).metadata or {}
    raw_pandas = schema_meta.get(b"pandas")
    if raw_pandas:
        parsed = json.loads(raw_pandas.decode("utf-8"))
        return parsed.get("attributes", {}).get("metadata", {})
    return {}


def build_loso_splits(
    parquet_files: list[Path],
    commercial_only: bool = False,
) -> list[tuple[str, list[Path], list[Path]]]:
    """Groups trials strictly by subject_id and yields (held_out_subject, train_paths, test_paths)."""
    by_subject: dict[str, list[Path]] = {}
    for path in sorted(parquet_files):
        meta = read_trial_metadata(path)
        if commercial_only and meta.get("license_scope") != "commercial_ok":
            continue
        subj = meta.get("subject_id", path.parent.name)
        by_subject.setdefault(subj, []).append(path)

    subjects = sorted(by_subject.keys())
    splits: list[tuple[str, list[Path], list[Path]]] = []
    for test_subj in subjects:
        test_paths = by_subject[test_subj]
        train_paths = [p for s in subjects if s != test_subj for p in by_subject[s]]
        splits.append((test_subj, train_paths, test_paths))
    return splits
