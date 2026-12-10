from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

SENSOR_ORDER = ["trunk", "pelvis", "l_thigh", "r_thigh", "l_shank", "r_shank"]


@dataclass(frozen=True)
class TrialMetadata:
    trial_id: str
    subject_id: str
    activity: str
    mass_kg: float
    height_m: float
    sample_rate_hz: float
    license_scope: str  # "commercial_ok" or "research_only"
    source_dataset: str


def save_canonical_trial_parquet(
    out_path: Path,
    meta: TrialMetadata,
    timestamps_s: np.ndarray,      # (T,)
    acc_local: np.ndarray,         # (T, 6, 3) m/s^2
    gyro_local: np.ndarray,        # (T, 6, 3) rad/s
    grf_left_bw: np.ndarray,       # (T, 3) [fx, fy, fz] normalized to BW
    grf_right_bw: np.ndarray,      # (T, 3) [fx, fy, fz] normalized to BW
) -> None:
    """Writes a standardized trial to Parquet for training, LOSO eval, and API replay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, np.ndarray] = {"time_s": timestamps_s.astype(np.float64)}

    for idx, name in enumerate(SENSOR_ORDER):
        for axis_i, axis in enumerate(["x", "y", "z"]):
            cols[f"{name}_acc_{axis}"] = acc_local[:, idx, axis_i].astype(np.float32)
            cols[f"{name}_gyro_{axis}"] = gyro_local[:, idx, axis_i].astype(np.float32)

    for axis_i, axis in enumerate(["x", "y", "z"]):
        cols[f"grf_l_{axis}_bw"] = grf_left_bw[:, axis_i].astype(np.float32)
        cols[f"grf_r_{axis}_bw"] = grf_right_bw[:, axis_i].astype(np.float32)

    df = pd.DataFrame(cols)
    df.attrs["metadata"] = meta.__dict__
    df.to_parquet(out_path, index=False)
