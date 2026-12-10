import numpy as np


def solve_s2s_tilt_matrices(
    calib_acc: np.ndarray,
    calib_gyro: np.ndarray,
    max_gyro_rms: float = 0.15,) -> tuple[np.ndarray, float]:
    """
    Computes 3x3 rotation matrices aligning each IMU's resting gravity vector to +Z [0, 0, 1].

    Args:
        calib_acc: shape (N, 6, 3) stationary accelerometer frames (m/s^2).
        calib_gyro: shape (N, 6, 3) stationary gyroscope frames (rad/s).
        max_gyro_rms: motion rejection threshold (rad/s).

    Returns:
        rot_matrices: shape (6, 3, 3) float32 rotation matrices.
        gyro_rms: measured rotational noise during calibration.
    """
    gyro_rms = float(np.sqrt(np.mean(np.square(calib_gyro))))
    if gyro_rms > max_gyro_rms:
        raise ValueError(
            f"Motion detected during calibration (gyro_rms={gyro_rms:.4f} > {max_gyro_rms})"
        )

    mean_acc = np.mean(calib_acc, axis=0)  # shape (6, 3)
    target_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rot_matrices = np.zeros((6, 3, 3), dtype=np.float32)

    for idx in range(6):
        v = mean_acc[idx].astype(np.float64)
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            raise ValueError(f"Sensor {idx} reported near-zero acceleration during calibration.")
        v_hat = v / norm

        cross = np.cross(v_hat, target_up)
        dot = float(np.dot(v_hat, target_up))
        if np.linalg.norm(cross) < 1e-8:
            rot_matrices[idx] = (
                np.eye(3, dtype=np.float32)
                if dot > 0
                else np.diag([1.0, -1.0, -1.0]).astype(np.float32)
            )
        else:
            vx = np.array(
                [
                    [0.0, -cross[2], cross[1]],
                    [cross[2], 0.0, -cross[0]],
                    [-cross[1], cross[0], 0.0],
                ],
                dtype=np.float64,
            )
            r = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * (1.0 / (1.0 + dot))
            rot_matrices[idx] = r.astype(np.float32)

    return rot_matrices, gyro_rms