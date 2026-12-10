from fastapi.testclient import TestClient
from grf_api.server import app

SENSOR_IDS = ["trunk", "pelvis", "l_thigh", "r_thigh", "l_shank", "r_shank"]


def test_websocket_calibration_and_grf_stream() -> None:
    client = TestClient(app)

    # 1. Create session
    res = client.post("/v1/grf/sessions", json={"mass_kg": 75.0, "height_m": 1.78})
    assert res.status_code == 200
    data = res.json()
    ws_url = data["ws_url"]

    # 2. Connect WebSocket, calibrate with tilted sensors, and stream frames
    with client.websocket_connect(ws_url) as ws:
        for seq in range(300):
            sensors = [
                {"id": sid, "acc": [1.2, -0.8, 9.7], "gyro": [0.002, -0.001, 0.0]}
                for sid in SENSOR_IDS
            ]
            ws.send_json({"type": "calibrate", "seq": seq, "timestamp_us": seq * 10000, "sensors": sensors})

        calib_msg = ws.receive_json()
        assert calib_msg["type"] == "calibrated"
        assert calib_msg["status"] == "READY"

        # First 19 frames fill the causal window; frame 20 returns a prediction
        last_reply = {}
        for seq in range(300, 325):
            sensors = [
                {"id": sid, "acc": [1.2, -0.8, 9.7], "gyro": [0.0, 0.0, 0.0]}
                for sid in SENSOR_IDS
            ]
            ws.send_json({"type": "imu_frame", "seq": seq, "timestamp_us": seq * 10000, "sensors": sensors})
            last_reply = ws.receive_json()

        assert last_reply["type"] == "grf_prediction"
        assert last_reply["quality"] == "OK"
        assert abs(last_reply["net_grf_bw"]["fz"] - 1.0) < 0.01
