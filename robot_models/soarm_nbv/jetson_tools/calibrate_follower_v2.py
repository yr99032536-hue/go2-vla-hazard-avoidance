from pathlib import Path
import os
import json
import scservo_sdk as scs

def main():
    port = os.environ.get("FOLLOWER_PORT", "").strip()
    if not port:
        raise SystemExit("Set FOLLOWER_PORT before measuring the zero pose.")

    port_handler = scs.PortHandler(port)
    packet_handler = scs.PacketHandler(0)

    if not port_handler.openPort():
        raise SystemExit(f"Failed to open port {port}")
    try:
        capture(port_handler, packet_handler)
    finally:
        port_handler.closePort()


def capture(port_handler, packet_handler):
    if not port_handler.setBaudRate(1000000):
        raise SystemExit("Failed to set baudrate")

    print("="*50)
    print("   SO-ARM FOLLOWER CALIBRATION TOOL V2 (JETSON)   ")
    print("="*50)
    print("\n>>> Disabling motor torque...")

    for i in range(1, 7):
        comm, error = packet_handler.write1ByteTxRx(port_handler, i, 40, 0)
        if comm != scs.COMM_SUCCESS or error:
            raise SystemExit(f"Failed to disable torque for joint {i}. Measurement stopped.")

    print(">>> Motors are now loose!")
    print("\n[INSTRUCTION]")
    print("1. Please manually move the Follower Arm to its exact ZERO (neutral) position.")
    print("2. Ensure it physically perfectly matches the zero pose of the Leader Arm.")
    print("3. Hold it steadily in that position.")
    input("\nPress ENTER when ready to capture the new Homing Offsets... ")

    print("\n>>> Capturing motor positions...")

    new_offsets = {}
    for i in range(1, 7):
        pos, comm, error = packet_handler.read2ByteTxRx(port_handler, i, 56) # Present_Position
        if comm == scs.COMM_SUCCESS and error == 0:
            if not 0 <= pos <= 4095:
                raise ValueError(f"Out-of-range position for motor {i}")
            new_offsets[i] = pos - 2048
        else:
            raise SystemExit(f"Joint {i} read failed. No measurements saved.")

    # A single neutral pose does not provide the follower's travel limits.
    output = Path(os.environ.get("FOLLOWER_ZERO_REPORT", "follower-zero.json")).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as report:
        json.dump({"zero_offsets_ticks": new_offsets}, report, indent=2)
    print(f"Neutral pose saved to {output}. Range calibration is unchanged.")


if __name__ == "__main__":
    main()
