import numpy as np


def rotmat_to_quat(r: np.ndarray) -> np.ndarray:
    """Converts a 3x3 rotation matrix to scalar-first unit quaternion [w, x, y, z]."""
    m00, m01, m02 = float(r[0, 0]), float(r[0, 1]), float(r[0, 2])
    m10, m11, m12 = float(r[1, 0]), float(r[1, 1]), float(r[1, 2])
    m20, m21, m22 = float(r[2, 0]), float(r[2, 1]), float(r[2, 2])

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m21 - m12) * s
        y = (m02 - m20) * s
        z = (m10 - m01) * s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * np.sqrt(1.0 + m00 - m11 - m22)
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * np.sqrt(1.0 + m11 - m00 - m22)
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m22 - m00 - m11)
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    return (q / np.linalg.norm(q)).astype(np.float32)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for batches of scalar-first quaternions (..., 4)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def quat_rotate_vectors(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotates (6, 3) vectors from local sensor frame to Z-up world frame using (6, 4) quats."""
    v_quat = np.zeros((v.shape[0], 4), dtype=q.dtype)
    v_quat[:, 1:] = v
    rotated = quat_multiply(quat_multiply(q, v_quat), quat_conjugate(q))
    return rotated[:, 1:]


class MultiNodeOrientationTracker:
    """
    Tracks 3D anatomical orientation for 6 IMUs at fixed dt.
    Supports both raw 6-axis (Madgwick AHRS) and onboard-fused 9-axis quaternions.
    """

    def __init__(self, fs_hz: float = 100.0, beta: float = 0.04, num_nodes: int = 6) -> None:
        self.dt = 1.0 / fs_hz
        self.beta = beta
        self.num_nodes = num_nodes
        self.q_world = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (num_nodes, 1))
        self.q_quat_offset: np.ndarray | None = None

    def initialize_from_s2s(
        self,
        rot_matrices: np.ndarray,
        initial_sensor_quats: np.ndarray | None = None,
    ) -> None:
        """Aligns tracker state to the calibrated neutral standing pose."""
        q_init = np.stack([rotmat_to_quat(rot_matrices[i]) for i in range(self.num_nodes)], axis=0).astype(np.float64)
        self.q_world = q_init
        if initial_sensor_quats is not None:
            q_s = initial_sensor_quats.astype(np.float64)
            q_s /= np.linalg.norm(q_s, axis=-1, keepdims=True)
            self.q_quat_offset = quat_multiply(q_init, quat_conjugate(q_s))
        else:
            self.q_quat_offset = None

    def step(
        self,
        acc_local: np.ndarray,
        gyro_local: np.ndarray,
        sensor_quats: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if sensor_quats is not None:
            q_s = sensor_quats.astype(np.float64)
            q_s /= np.maximum(np.linalg.norm(q_s, axis=-1, keepdims=True), 1e-8)
            if self.q_quat_offset is None:
                self.q_quat_offset = quat_multiply(self.q_world, quat_conjugate(q_s))
            self.q_world = quat_multiply(self.q_quat_offset, q_s)
            self.q_world /= np.linalg.norm(self.q_world, axis=-1, keepdims=True)
        else:
            q = self.q_world
            q0, q1, q2, q3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            gx = gyro_local[:, 0].astype(np.float64)
            gy = gyro_local[:, 1].astype(np.float64)
            gz = gyro_local[:, 2].astype(np.float64)

            q_dot0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz)
            q_dot1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy)
            q_dot2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx)
            q_dot3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx)

            acc_norm = np.linalg.norm(acc_local.astype(np.float64), axis=-1)
            valid = acc_norm > 1e-4
            if np.any(valid):
                a = acc_local[valid].astype(np.float64) / acc_norm[valid, None]
                ax, ay, az = a[:, 0], a[:, 1], a[:, 2]
                vq0, vq1, vq2, vq3 = q0[valid], q1[valid], q2[valid], q3[valid]

                f1 = 2.0 * (vq1 * vq3 - vq0 * vq2) - ax
                f2 = 2.0 * (vq0 * vq1 + vq2 * vq3) - ay
                f3 = 2.0 * (0.5 - vq1 * vq1 - vq2 * vq2) - az

                s0 = -2.0 * vq2 * f1 + 2.0 * vq1 * f2
                s1 = 2.0 * vq3 * f1 + 2.0 * vq0 * f2 - 4.0 * vq1 * f3
                s2 = -2.0 * vq0 * f1 + 2.0 * vq3 * f2 - 4.0 * vq2 * f3
                s3 = 2.0 * vq1 * f1 + 2.0 * vq2 * f2

                grad = np.stack([s0, s1, s2, s3], axis=-1)
                grad_norm = np.maximum(np.linalg.norm(grad, axis=-1, keepdims=True), 1e-12)
                grad /= grad_norm

                q_dot0[valid] -= self.beta * grad[:, 0]
                q_dot1[valid] -= self.beta * grad[:, 1]
                q_dot2[valid] -= self.beta * grad[:, 2]
                q_dot3[valid] -= self.beta * grad[:, 3]

            q_next = q + np.stack([q_dot0, q_dot1, q_dot2, q_dot3], axis=-1) * self.dt
            q_next /= np.linalg.norm(q_next, axis=-1, keepdims=True)
            self.q_world = q_next

        q_f32 = self.q_world.astype(np.float32)
        acc_world = quat_rotate_vectors(q_f32, acc_local.astype(np.float32))
        gyro_world = quat_rotate_vectors(q_f32, gyro_local.astype(np.float32))
        return acc_world, gyro_world, q_f32
