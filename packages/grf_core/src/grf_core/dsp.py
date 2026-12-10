import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi


class CausalButterworthFilter:
    """Sample-by-sample strictly causal low-pass filter for (6, 3) sensor streams."""

    def __init__(
        self,
        cutoff_hz: float = 20.0,
        fs_hz: float = 100.0,
        order: int = 2,
        num_channels: int = 18,
    ) -> None:
        nyq = 0.5 * fs_hz
        self.b, self.a = butter(order, cutoff_hz / nyq, btype="low")
        self.base_zi = lfilter_zi(self.b, self.a)
        self.num_channels = num_channels
        self.zi: np.ndarray | None = None

    def reset(self) -> None:
        self.zi = None

    def step(self, sample_6x3: np.ndarray) -> np.ndarray:
        flat = sample_6x3.reshape(1, self.num_channels).astype(np.float64)
        if self.zi is None:
            # Initialize filter state at first sample value to prevent startup ringing
            self.zi = self.base_zi[:, None] * flat
        filtered, self.zi = lfilter(self.b, self.a, flat, axis=0, zi=self.zi)
        return filtered.reshape(6, 3).astype(np.float32)