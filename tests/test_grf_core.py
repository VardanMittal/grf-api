import numpy as np
import pytest
from grf_core import (
    CausalButterworthFilter,
    GRAVITY_MPS2,
    compute_newton_euler_baseline_bw,
    solve_s2s_tilt_matrices,
)


def test_static_1g_gravity_invariant() -> None:
    # Tilted sensors at rest (magnitude == 1g)
    tilted_acc = np.tile(np.array([1.5, -2.1, 9.4609], dtype=np.float32), (300, 6, 1))
    quiet_gyro = np.zeros((300, 6, 3), dtype=np.float32)

    rot_mats, gyro_rms = solve_s2s_tilt_matrices(tilted_acc, quiet_gyro)
    assert gyro_rms == 0.0

    aligned = np.einsum("sij,sj->si", rot_mats, tilted_acc[0])
    f_bw = compute_newton_euler_baseline_bw(aligned)
    np.testing.assert_allclose(f_bw, np.array([0.0, 0.0, 1.0], dtype=np.float32), atol=1e-4)


def test_calibration_rejects_subject_motion() -> None:
    acc = np.tile(np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float32), (100, 6, 1))
    moving_gyro = np.full((100, 6, 3), 0.35, dtype=np.float32)
    with pytest.raises(ValueError, match="Motion detected"):
        solve_s2s_tilt_matrices(acc, moving_gyro)


def test_filter_strict_causality() -> None:
    rng = np.random.default_rng(42)
    stream_a = rng.standard_normal((50, 6, 3)).astype(np.float32)
    stream_b = stream_a.copy()
    stream_b[25:] += 100.0  # Perturb future frames starting at t=25

    flt_a = CausalButterworthFilter()
    flt_b = CausalButterworthFilter()

    for t in range(25):
        out_a = flt_a.step(stream_a[t])
        out_b = flt_b.step(stream_b[t])
        np.testing.assert_array_equal(out_a, out_b)  # Bitwise identical up to t=24