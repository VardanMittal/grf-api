from collections import deque
import time
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from grf_core import (
    CausalButterworthFilter,
    MultiNodeOrientationTracker,
    compute_newton_euler_baseline_bw,
    solve_s2s_tilt_matrices,
)

grf_router = APIRouter(prefix="/v1/grf", tags=["GRF-API"])
SENSOR_ORDER = ["trunk", "pelvis", "l_thigh", "r_thigh", "l_shank", "r_shank"]


class SessionCreateRequest(BaseModel):
    mass_kg: float = Field(..., gt=25.0, lt=250.0)
    height_m: float = Field(..., gt=1.0, lt=2.4)
    sample_rate_hz: float = Field(default=100.0, ge=50.0, le=500.0)


class StreamSessionState:
    def __init__(self, profile: SessionCreateRequest, window_size: int = 20) -> None:
        self.profile = profile
        self.window: deque[np.ndarray] = deque(maxlen=window_size)
        self.acc_filter = CausalButterworthFilter(cutoff_hz=20.0, fs_hz=profile.sample_rate_hz)
        self.gyro_filter = CausalButterworthFilter(cutoff_hz=20.0, fs_hz=profile.sample_rate_hz)
        self.tracker = MultiNodeOrientationTracker(fs_hz=profile.sample_rate_hz, beta=0.04)
        self.is_calibrated: bool = False
        self.static_gain_fz: float = 1.0
        self.calib_acc: list[np.ndarray] = []
        self.calib_gyro: list[np.ndarray] = []
        self.calib_quat: list[np.ndarray] = []


ACTIVE_SESSIONS: dict[str, StreamSessionState] = {}


def _parse_sensors(sensors: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    acc = np.array([s["acc"] for s in sensors], dtype=np.float32)
    gyro = np.array([s["gyro"] for s in sensors], dtype=np.float32)
    if all("quat" in s and s["quat"] is not None for s in sensors):
        quat = np.array([s["quat"] for s in sensors], dtype=np.float32)
    else:
        quat = None
    return acc, gyro, quat


@grf_router.get("/health")
async def health() -> dict:
    return {
        "service": "GRF-API",
        "status": "ok",
        "model": "M0_newton_euler_ahrs",
        "supports_6axis": True,
        "supports_9axis_quat": True,
    }


@grf_router.post("/sessions")
async def create_session(req: SessionCreateRequest) -> dict:
    session_id = f"grf_{int(time.time() * 1000)}"
    ACTIVE_SESSIONS[session_id] = StreamSessionState(profile=req)
    return {
        "session_id": session_id,
        "ws_url": f"/v1/grf/stream/{session_id}",
        "expected_rate_hz": req.sample_rate_hz,
        "sensor_order": SENSOR_ORDER,
    }


@grf_router.websocket("/stream/{session_id}")
async def stream_grf(websocket: WebSocket, session_id: str) -> None:
    state = ACTIVE_SESSIONS.get(session_id)
    if state is None:
        await websocket.close(code=4404, reason="Unknown session_id")
        return

    await websocket.accept()
    calib_target_frames = int(3.0 * state.profile.sample_rate_hz)

    try:
        while True:
            t0 = time.perf_counter()
            msg = await websocket.receive_json()
            msg_type = msg.get("type")
            acc, gyro, quat = _parse_sensors(msg["sensors"])

            if msg_type == "calibrate":
                state.calib_acc.append(acc)
                state.calib_gyro.append(gyro)
                if quat is not None:
                    state.calib_quat.append(quat)

                if len(state.calib_acc) >= calib_target_frames:
                    try:
                        acc_arr = np.stack(state.calib_acc, axis=0)
                        gyro_arr = np.stack(state.calib_gyro, axis=0)
                        rot_mats, gyro_rms = solve_s2s_tilt_matrices(acc_arr, gyro_arr)
                        init_quat = np.mean(np.stack(state.calib_quat, axis=0), axis=0) if state.calib_quat else None
                        state.tracker.initialize_from_s2s(rot_mats, init_quat)

                        aligned_mean = np.einsum("sij,sj->si", rot_mats, acc_arr.mean(axis=0))
                        f_stand = compute_newton_euler_baseline_bw(aligned_mean)
                        state.static_gain_fz = float(1.0 / max(float(f_stand[2]), 0.5))
                        state.is_calibrated = True

                        await websocket.send_json({
                            "type": "calibrated",
                            "status": "READY",
                            "orientation_mode": "9axis_quat" if init_quat is not None else "6axis_madgwick",
                            "static_gain_fz": round(state.static_gain_fz, 4),
                            "gyro_rms": round(gyro_rms, 4),
                        })
                    except ValueError as exc:
                        state.calib_acc.clear()
                        state.calib_gyro.clear()
                        state.calib_quat.clear()
                        await websocket.send_json({
                            "type": "error",
                            "code": "CALIBRATION_FAILED",
                            "detail": str(exc),
                        })
                continue

            if msg_type == "imu_frame":
                acc_f = state.acc_filter.step(acc)
                gyro_f = state.gyro_filter.step(gyro)
                acc_world, gyro_world, q_world = state.tracker.step(acc_f, gyro_f, quat)

                f_phys = compute_newton_euler_baseline_bw(acc_world)
                f_phys[2] *= state.static_gain_fz

                feat = np.concatenate([acc_world.ravel(), gyro_world.ravel(), q_world.ravel()])
                state.window.append(feat)

                if len(state.window) < state.window.maxlen:
                    await websocket.send_json({
                        "type": "buffering",
                        "frames": len(state.window),
                    })
                    continue

                compute_ms = (time.perf_counter() - t0) * 1000.0
                await websocket.send_json({
                    "type": "grf_prediction",
                    "seq": msg["seq"],
                    "timestamp_us": msg["timestamp_us"],
                    "net_grf_bw": {
                        "fx": round(float(f_phys[0]), 4),
                        "fy": round(float(f_phys[1]), 4),
                        "fz": round(float(f_phys[2]), 4),
                    },
                    "quality": "OK" if state.is_calibrated else "UNCALIBRATED",
                    "compute_ms": round(compute_ms, 3),
                })
    except WebSocketDisconnect:
        ACTIVE_SESSIONS.pop(session_id, None)