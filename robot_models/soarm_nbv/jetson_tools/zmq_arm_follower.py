"""Six-servo follower. Hardware configuration must come from the local robot."""
import json
import os
from pathlib import Path
import time


def load_ranges(path):
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object with six follower joints")
    ranges = {}
    for key, entry in data.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid calibration entry: {key}")
        motor = entry.get("id", key)
        if isinstance(motor, str) and motor.isdecimal():
            motor = int(motor)
        lo, hi = entry.get("range_min"), entry.get("range_max")
        if (type(motor) is not int or motor not in range(1, 7) or motor in ranges
                or type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= 4095):
            raise ValueError(f"Invalid or duplicate follower range: {key}")
        ranges[motor] = entry
    if len(ranges) != 6:
        raise ValueError("Follower calibration must contain IDs 1 through 6")
    return ranges


def deg_to_tick(joint_id, deg, ranges):
    cal = ranges[joint_id]
    rmin, rmax = cal["range_min"], cal["range_max"]

    if joint_id == 6:
        # 그리퍼: 리더에서 0~100 범위로 전송됨 (LeRobot RANGE_0_100 모드)
        # 0~100 → range_min~range_max 선형 매핑
        pct = max(0.0, min(100.0, deg))
        tick = rmin + (pct / 100.0) * (rmax - rmin)
    else:
        # 일반 관절: degree → tick (LeRobot 공식)
        mid = (rmin + rmax) / 2.0
        tick = (deg * 4095.0 / 360.0) + mid

    tick = int(max(rmin, min(rmax, tick)))
    return tick

def main():
    port = os.environ.get("FOLLOWER_PORT", "").strip()
    pc_ip = os.environ.get("LEADER_IP", "").strip()
    path = os.environ.get("FOLLOWER_CALIBRATION", "").strip()
    if not port or not pc_ip or not path:
        raise SystemExit("Set FOLLOWER_PORT, LEADER_IP and FOLLOWER_CALIBRATION before connecting.")
    ranges = load_ranges(path)
    import numpy as np
    import scservo_sdk as scs
    import zmq

    port_handler = scs.PortHandler(port)
    packet_handler = scs.PacketHandler(0)
    if not port_handler.openPort():
        raise SystemExit(f"Failed to open port {port}")
    try:
        if not port_handler.setBaudRate(1000000):
            raise SystemExit("Failed to set baudrate")
        with zmq.Context() as context, context.socket(zmq.SUB) as socket:
            socket.setsockopt(zmq.RCVHWM, 1)
            socket.setsockopt(zmq.CONFLATE, 1)
            socket.setsockopt_string(zmq.SUBSCRIBE, "")
            socket.connect(f"tcp://{pc_ip}:5556")
            stream_targets(port_handler, packet_handler, socket, ranges, scs, zmq, np)
    finally:
        port_handler.closePort()


def stream_targets(port_handler, packet_handler, socket, ranges, scs, zmq, np):
    group_write = scs.GroupSyncWrite(port_handler, packet_handler, 42, 2)
    try:
        for i in range(1, 7):
            for address, value in ((40, 1), (41, 254)):
                comm, error = packet_handler.write1ByteTxRx(port_handler, i, address, value)
                if comm != scs.COMM_SUCCESS or error:
                    raise RuntimeError(f"Could not initialize motor {i}")
        while True:
            try:
                raw = socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                time.sleep(0.001)
                continue

            if len(raw) != 24:
                continue
            target_deg = np.frombuffer(raw, dtype=np.float32)
            if not np.isfinite(target_deg).all():
                print("Ignoring non-finite joint targets")
                continue

            group_write.clearParam()
            for i in range(6):
                joint_id = i + 1
                tick = deg_to_tick(joint_id, target_deg[i], ranges)
                param = [scs.SCS_LOBYTE(tick), scs.SCS_HIBYTE(tick)]
                if not group_write.addParam(joint_id, param):
                    raise RuntimeError(f"Could not queue motor {joint_id}")

            if group_write.txPacket() != scs.COMM_SUCCESS:
                raise RuntimeError("Failed to send joint targets")

    except KeyboardInterrupt:
        print("\nStopping follower...")
    finally:
        for i in range(1, 7):
            packet_handler.write1ByteTxRx(port_handler, i, 40, 0) # Torque_Disable


if __name__ == "__main__":
    main()
