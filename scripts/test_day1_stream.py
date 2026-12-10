import asyncio
import json
import time
import httpx
import numpy as np
import websockets

SENSOR_IDS = ["trunk", "pelvis", "l_thigh", "r_thigh", "l_shank", "r_shank"]


async def main() -> None:
    base_http = "http://127.0.0.1:8000"
    base_ws = "ws://127.0.0.1:8000"

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{base_http}/v1/grf/sessions",
            json={"mass_kg": 75.0, "height_m": 1.78},
        )
        session = resp.json()
        print("Created GRF-API session:", session)

    latencies_ms: list[float] = []
    async with websockets.connect(f"{base_ws}{session['ws_url']}") as ws:
        # 1. Stream 300 calibration frames (tilted sensor orientation)
        for seq in range(300):
            sensors = [
                {"id": sid, "acc": [1.2, -0.8, 9.7], "gyro": [0.005, -0.004, 0.002]}
                for sid in SENSOR_IDS
            ]
            await ws.send(json.dumps({
                "type": "calibrate",
                "seq": seq,
                "timestamp_us": seq * 10000,
                "sensors": sensors,
            }))
        print("Calibration result:", json.loads(await ws.recv()))

        # 2. Stream 500 frames at 100 Hz (10 ms interval)
        for seq in range(300, 800):
            phase = 2 * np.pi * 1.8 * (seq / 100.0)
            vertical_mod = 9.7 + 3.5 * np.sin(phase)
            sensors = [
                {
                    "id": sid,
                    "acc": [1.2, -0.8, float(vertical_mod)],
                    "gyro": [0.1, 0.4 * np.cos(phase), 0.05],
                }
                for sid in SENSOR_IDS
            ]
            t_send = time.perf_counter()
            await ws.send(json.dumps({
                "type": "imu_frame",
                "seq": seq,
                "timestamp_us": seq * 10000,
                "sensors": sensors,
            }))
            reply = json.loads(await ws.recv())
            rtt_ms = (time.perf_counter() - t_send) * 1000.0
            if reply["type"] == "grf_prediction":
                latencies_ms.append(rtt_ms)
                if seq % 100 == 0:
                    print(
                        f"Seq {seq}: net_grf_bw={reply['net_grf_bw']}, "
                        f"server_compute={reply['compute_ms']}ms, RTT={rtt_ms:.2f}ms"
                    )
            await asyncio.sleep(0.01)

    print(
        f"\nGRF-API Day 1 Benchmark -> "
        f"p50 RTT: {np.percentile(latencies_ms, 50):.2f}ms | "
        f"p99 RTT: {np.percentile(latencies_ms, 99):.2f}ms"
    )


if __name__ == "__main__":
    asyncio.run(main())