"""Step-by-step servo hardware test. Prints what it does and when.

    python3 servo_test.py            # test channel 1 (pan)
    python3 servo_test.py 3          # test channel 3 (trigger)
    python3 servo_test.py 1 --loop   # keep re-checking I2C while you fix wiring
"""

import sys
import time

from turret import Turret, find_port


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_i2c(t):
    found = "found" in t.send("I")
    stamp("PCA9685 on I2C: " + ("FOUND" if found else "MISSING"))
    return found


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    channel = int(args[0]) if args else 1
    loop = "--loop" in sys.argv

    stamp("Step 1: connecting to the Nano over USB...")
    port = find_port()
    t = Turret(port)
    stamp(f"Connected on {port}. Nano firmware is running.")

    stamp("Step 2: asking the Nano whether it can see the PCA9685 (I2C address 0x40)...")
    if loop:
        stamp("Loop mode: re-checking every second. Fix wiring until it says FOUND. Ctrl+C to stop.")
        while not check_i2c(t):
            time.sleep(1)
    elif not check_i2c(t):
        print("""
  The Nano cannot talk to the PCA9685, so no servo will move. Check the 4 logic wires
  (these go to the 6-pin header on the SIDE of the PCA9685, labeled GND OE SCL SDA VCC V+):
    Nano GND -> PCA9685 GND
    Nano 5V  -> PCA9685 VCC   (the small power LED on the PCA9685 should light up)
    Nano A4  -> PCA9685 SDA
    Nano A5  -> PCA9685 SCL   (SDA/SCL swapped is the most common mistake)
  Re-run with --loop to watch it turn FOUND as you fix it.
""")
        t.close()
        return

    stamp(f"Step 3: sweeping channel {channel}. WATCH THE SERVO.")
    for deg in (90, 45, 135, 90):
        stamp(f"  channel {channel} -> {deg} deg")
        t.send(f"S{channel},{deg}")
        time.sleep(1.5)

    moved = input("Did the servo move (y/n)? ").strip().lower() == "y"
    if moved:
        stamp(f"Channel {channel} works.")
    else:
        print("""
  The PCA9685 is responding but the servo is not moving. Check servo power:
    - External 5-6V supply goes to the BLUE SCREW TERMINAL (V+ and GND), and is switched on.
    - Servo plug is on the column labeled with this channel number, with the
      brown/black wire on the GND row (the edge of the board), signal (yellow/orange) on PWM.
    - Try the servo on a different channel and run: python3 servo_test.py <channel>
""")
    t.close()


if __name__ == "__main__":
    main()
