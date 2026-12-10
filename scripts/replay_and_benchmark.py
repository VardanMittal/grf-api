import asyncio
import json
from pathlib import Path
import httpx
import numpy as np
import pandas as pd
import websockets

from grf_ml.data.schema import SENSOR_ORDER
from grf_ml.eval.metrics import build_loso_splits, evaluate_3d_grf, read_trial_metadata


async def replay_trial(parquet_path: Path, base_http: str = "http://127.0.0.1:8000") -> dict:
    meta = read_trial_metadata(parquet_path)
    df = pd.read_parquet(parquet_path)
    fs_hz = float(meta.get("sample_rate_hz", 100.0))
    calib_frames = int(3.0 * fs_hz)

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{base_http}/v1/grf/sessions",
            json={
                "mass_kg": float(meta.get("mass_kg", 75.0)),
                "height_m": float(meta.get("height_m", 1.75)),
                "sample_rate_hz": fs_hz,
            },
        )
        sess = resp.json()

    ws_url = base_http.replace("http://", "ws://") + sess["ws_url"]
    preds_by_seq: dict[int, list[float]] = {}

    async with websockets.connect(ws_url) as ws:
        for seq in range(len(df)):
            row = df.iloc[seq]
            sensors = [
                {
                    "id": name,
                    "acc": [float(row[f"{name}_acc_x"]), float(row[f"{name}_acc_y"]), float(row[f"{name}_acc_z"])],
                    "gyro": [float(row[f"{name}_gyro_x"]), float(row[f"{name}_gyro_y"]), float(row[f"{name}_gyro_z"])],
                }
                for name in SENSOR_ORDER
            ]
            msg_type = "calibrate" if seq < calib_frames else "imu_frame"
            await ws.send(json.dumps({
                "type": msg_type,
                "seq": seq,
                "timestamp_us": int(row["time_s"] * 1e6),
                "sensors": sensors,
            }))

            if seq == calib_frames - 1 or seq >= calib_frames:
                reply = json.loads(await ws.recv())
                if reply["type"] == "grf_prediction":
                    g = reply["net_grf_bw"]
                    preds_by_seq[int(reply["seq"])] = [g["fx"], g["fy"], g["fz"]]

    valid_seqs = sorted(preds_by_seq.keys())
    y_pred = np.array([preds_by_seq[s] for s in valid_seqs], dtype=np.float32)
    y_true = np.column_stack([
        df["grf_l_x_bw"].to_numpy()[valid_seqs] + df["grf_r_x_bw"].to_numpy()[valid_seqs],
        df["grf_l_y_bw"].to_numpy()[valid_seqs] + df["grf_r_y_bw"].to_numpy()[valid_seqs],
        df["grf_l_z_bw"].to_numpy()[valid_seqs] + df["grf_r_z_bw"].to_numpy()[valid_seqs],
    ]).astype(np.float32)

    return evaluate_3d_grf(y_true, y_pred, dt_s=1.0 / fs_hz)


async def main() -> None:
    files = list(Path("data/processed").rglob("*.parquet"))
    splits = build_loso_splits(files, commercial_only=True)
    print(f"Loaded {len(files)} commercial-approved trials across {len(splits)} subjects.\n")

    for held_out_subj, _train, test_files in splits:
        for trial_path in test_files:
            metrics = await replay_trial(trial_path)
            v = metrics["vgrf_z"]
            ap = metrics["ap_x"]
            print(
                f"[LOSO Subject {held_out_subj} | {trial_path.name}] "
                f"vGRF RMSE={v.rmse_bw:.4f} BW ({v.rrmse_pct:.2f}%, r={v.pearson_r}) | "
                f"AP RMSE={ap.rmse_bw:.4f} BW ({ap.rrmse_pct:.2f}%)"
            )


if __name__ == "__main__":
    asyncio.run(main())
