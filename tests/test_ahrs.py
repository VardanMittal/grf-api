import numpy as np
from grf_core import MultiNodeOrientationTracker, solve_s2s_tilt_matrices


def test_madgwick_maintains_gravity_under_yaw_rotation() -> None:
    tilted_acc = np.tile(np.array([1.2, -0.8, 9.7009], dtype=np.float32), (100, 6, 1))
    quiet_gyro = np.zeros((100, 6, 3), dtype=np.float32)
    rot_mats, _ = solve_s2s_tilt_matrices(tilted_acc, quiet_gyro)

    tracker = MultiNodeOrientationTracker(fs_hz=100.0, beta=0.04)
    tracker.initialize_from_s2s(rot_mats)

    gyro_yaw = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (6, 1))
    for _ in range(100):
        acc_world, _, _ = tracker.step(tilted_acc[0], gyro_yaw)

    np.testing.assert_allclose(acc_world[:, 2], 9.80665, atol=0.15)