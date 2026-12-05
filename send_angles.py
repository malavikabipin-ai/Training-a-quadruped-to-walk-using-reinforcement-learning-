"""Send servo angles to the ESP32-S2 mini over USB serial (PySerial). No simulator or policy needed.

Servo order (ESP index): R1 R2 L1 L2 R4 R3 L3 L4  ->  indices 0..7

Examples (venv active, Serial Monitor closed):
  python send_angles.py --port /dev/ttyACM0 --stand                   # standing pose
  python send_angles.py --port /dev/ttyACM0 --sweep 0                 # move servo 0 slowly +-15 deg around standing
  python send_angles.py --port /dev/ttyACM0 --angles 135,45,45,135,0,180,0,180
  python send_angles.py --port print --stand                          # only print the lines, send nothing
Stop with Ctrl+C.
"""
import argparse, math, sys, time

STAND = [135, 45, 45, 135, 0, 180, 0, 180]
MIN_DEG = [45, 0, 0, 45, 0, 0, 0, 0]       # same safe ranges as the ESP code
MAX_DEG = [180, 135, 135, 180, 180, 180, 180, 180]
NAMES = ["R1", "R2", "L1", "L2", "R4", "R3", "L3", "L4"]


def clamp(v):
    return [int(max(lo, min(hi, round(a)))) for a, lo, hi in zip(v, MIN_DEG, MAX_DEG)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True, help="e.g. /dev/ttyACM0, or 'print' to only print")
    p.add_argument("--baud", type=int, default=115200)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--stand", action="store_true", help="hold the standing pose")
    g.add_argument("--angles", help="8 comma-separated angles in ESP order")
    g.add_argument("--sweep", type=int, help="servo index 0..7 to move slowly around its standing angle")
    p.add_argument("--amp", type=float, default=15.0, help="sweep amplitude in degrees (default 15)")
    p.add_argument("--rate", type=float, default=50.0, help="lines per second (default 50)")
    a = p.parse_args()

    ser = None
    if a.port != "print":
        import serial
        ser = serial.Serial(); ser.port = a.port; ser.baudrate = a.baud; ser.timeout = 0.01
        ser.dtr = False; ser.rts = False   # do not pulse reset when opening (ESP32-S2 native USB)
        ser.open()
        time.sleep(1.0)

    def send(vals):
        line = ",".join(str(v) for v in clamp(vals))
        if ser is not None:
            ser.write((line + "\n").encode())
        else:
            print(line)

    dt = 1.0 / a.rate
    t0 = time.time()
    try:
        if a.stand:
            while True:
                send(STAND); time.sleep(dt)
        elif a.angles:
            vals = [float(x) for x in a.angles.split(",")]
            if len(vals) != 8:
                sys.exit("need exactly 8 angles")
            while True:
                send(vals); time.sleep(dt)
        else:
            i = a.sweep
            if not 0 <= i <= 7:
                sys.exit("sweep index must be 0..7")
            print(f"sweeping servo {i} ({NAMES[i]}) by +-{a.amp} deg around {STAND[i]}; Ctrl+C to stop")
            while True:
                v = list(STAND)
                v[i] = STAND[i] + a.amp * math.sin(2 * math.pi * 0.25 * (time.time() - t0))   # one swing every 4 s
                send(v); time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        if ser is not None:
            for _ in range(10):          # leave the servos at the standing pose
                send(STAND); time.sleep(dt)
            ser.close()


if __name__ == "__main__":
    main()