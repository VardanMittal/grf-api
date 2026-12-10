from pathlib import Path
import numpy as np
from grf_core.physics import GRAVITY_MPS2
from grf_ml.data.schema import TrialMetadata, save_canonical_trial_parquet


def synthesize_walking_trial(
    subject_id: str,
    mass_kg: float,
    height_m: float,
    cadence_hz: float,
    out_path: Path,
    duration_s: float = 10.0,
    fs_hz: float = 100.0,
) -> None:
    n = int(duration_s * fs_hz)
    t = np.arange(n, dtype=np.float64) / fs_hz
    calib_end = int(3.5 * fs_hz)

    grf_l = np.zeros((n, 3), dtype=np.float32)
    grf_r = np.zeros((n, 3), dtype=np.float32)
    grf_l[:calib_end, 2] = 0.50
    grf_r[:calib_end, 2] = 0.50

    t_walk = t[calib_end:] - t[calib_end]
    cycle = (t_walk * cadence_hz) % 1.0

    def _stance_vgrf(phi: np.ndarray) -> np.ndarray:
        in_stance = phi < 0.60
        s = np.clip(phi / 0.60, 0.0, 1.0)
        m_wave = 1.15 * np.sin(np.pi * s) + 0.25 * np.sin(3.0 * np.pi * s)
        return np.where(in_stance, np.maximum(m_wave, 0.0), 0.0)

    def _stance_ap(phi: np.ndarray) -> np.ndarray:
        in_stance = phi < 0.60
        s = np.clip(phi / 0.60, 0.0, 1.0)
        return np.where(in_stance, -0.18 * np.sin(2.0 * np.pi * s), 0.0)

    grf_l[calib_end:, 2] = _stance_vgrf(cycle)
    grf_r[calib_end:, 2] = _stance_vgrf((cycle + 0.5) % 1.0)
    grf_l[calib_end:, 0] = _stance_ap(cycle)
    grf_r[calib_end:, 0] = _stance_ap((cycle + 0.5) % 1.0)

    net_grf_bw = grf_l + grf_r
    com_specific_force = net_grf_bw * GRAVITY_MPS2

    rng = np.random.default_rng(abs(hash(subject_id)) % (2**32))
    acc_local = np.zeros((n, 6, 3), dtype=np.float32)
    gyro_local = np.zeros((n, 6, 3), dtype=np.float32)

    for s_idx in range(6):
        scale = 1.0 + 0.08 * (s_idx - 2)
        acc_local[:, s_idx, :] = com_specific_force * np.array([scale, 1.0, 1.0], dtype=np.float32)
        acc_local[:, s_idx, :] += rng.normal(0.0, 0.05, size=(n, 3)).astype(np.float32)
        gyro_local[calib_end:, s_idx, 1] = (1.5 if s_idx >= 2 else 0.2) * np.cos(2 * np.pi * cycle)
        gyro_local[:calib_end, s_idx, :] = rng.normal(0.0, 0.005, size=(calib_end, 3)).astype(np.float32)

    meta = TrialMetadata(
        trial_id=out_path.stem,
        subject_id=subject_id,
        activity="level_walking",
        mass_kg=mass_kg,
        height_m=height_m,
        sample_rate_hz=fs_hz,
        license_scope="commercial_ok",
        source_dataset="synthetic_benchmark_v1",
    )
    save_canonical_trial_parquet(
        out_path=out_path,
        meta=meta,
        timestamps_s=t,
        acc_local=acc_local,
        gyro_local=gyro_local,
        grf_left_bw=grf_l,
        grf_right_bw=grf_r,
    )


def main() -> None:
    out_dir = Path("data/processed/synthetic")
    subjects = [
        ("S01", 68.0, 1.72, 1.75),
        ("S02", 82.0, 1.83, 1.85),
        ("S03", 61.0, 1.65, 1.95),
    ]
    for sid, mass, height, cad in subjects:
        synthesize_walking_trial(sid, mass, height, cad, out_dir / f"{sid}_walk_01.parquet")
    print(f"Generated {len(subjects)} canonical trials in {out_dir}")


if __name__ == "__main__":
    main()
