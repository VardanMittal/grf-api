import numpy as np

GRAVITY_MPS2 = 9.80665

# Winter / Dempster anthropometric mass fractions for our 6-IMU layout:
# Order: [0: trunk, 1: pelvis, 2: l_thigh, 3: r_thigh, 4: l_shank, 5: r_shank]
_RAW_RATIOS = np.array([0.434, 0.142, 0.100, 0.100, 0.061, 0.061], dtype=np.float32)
DEFAULT_SEGMENT_RATIOS: np.ndarray = (_RAW_RATIOS / _RAW_RATIOS.sum()).astype(np.float32)

def compute_newton_euler_baseline_bw(
    specific_force_world: np.ndarray,
    segment_ratios: np.ndarray = DEFAULT_SEGMENT_RATIOS,) -> np.ndarray:
    """
    Computes net 3D Ground Reaction Force normalized to Body Weight (BW).

    Args:
        specific_force_world: shape (6, 3) accelerometer reading (a - g) in Z-up world frame (m/s^2).
        segment_ratios: shape (6,) anthropometric mass ratios summing to 1.0.

    Returns:
        f_phys_bw: shape (3,) [Fx, Fy, Fz] normalized to Body Weight (BW).
    """
    weighted_accel = np.einsum("i,ij->j", segment_ratios, specific_force_world)
    return (weighted_accel / GRAVITY_MPS2).astype(np.float32)