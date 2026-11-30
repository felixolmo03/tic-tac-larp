"""Laptop-side client for the turret firmware (arduino/turret/turret.ino).

Run directly for a quick hardware self-test:
    python3 turret.py            # auto-detect the Nano's port
    python3 turret.py /dev/cu.usbserial-1410
"""

import json
import sys
import time
from pathlib import Path

import serial
from serial.tools import list_ports

AIM_FILE = Path(__file__).with_name("aim.json")
CH_TRIGGER = 3
# Trigger defaults: full clockwise rest, full counterclockwise pull. Override in aim.json:
#   "trigger": {"rest": 210, "fire": -30, "hold_ms": 800}
# hold_ms covers the ~0.7 s the servo needs to swing 240 degrees, plus the push.
TRIGGER_DEFAULTS = {"rest": 210, "fire": -30, "hold_ms": 800}


def find_port():
    """Return the first serial port that looks like an Arduino Nano (CH340 or FTDI)."""
    for p in list_ports.comports():
        desc = f"{p.device} {p.description} {p.manufacturer}".lower()
        if any(k in desc for k in ("usbserial", "wchusbserial", "ch340", "ch34", "ftdi", "arduino", "usbmodem")):
            return p.device
    ports = [p.device for p in list_ports.comports()]
    raise RuntimeError(f"No Arduino found. Ports seen: {ports}. Is the Nano plugged in?")


class Turret:
    def __init__(self, port=None, baud=115200):
        self.ser = serial.Serial(port or find_port(), baud, timeout=10)
        # Force a clean reset (opening the port doesn't always do it), then wait for READY.
        # The Nano boots straight into the SAFE pose.
        for _ in range(2):
            self._reset()
            if self._wait_ready(5):
                break
        else:
            raise RuntimeError("Nano did not say READY. Is another program (larp.py, calibrate_aim.py, "
                               "Serial Monitor) using the port? If not, check servo power: a Nano that keeps "
                               "rebooting is usually a servo pulling the supply down.")
        self.aim = json.loads(AIM_FILE.read_text()) if AIM_FILE.exists() else {}
        self._configure()

    def _reset(self):
        """Pulse DTR: the Nano's auto-reset line."""
        self.ser.dtr = False
        time.sleep(0.1)
        self.ser.reset_input_buffer()
        self.ser.dtr = True

    def _wait_ready(self, seconds):
        """Read lines until the firmware's READY banner (ignores boot noise)."""
        self.ser.timeout = 0.5
        deadline = time.time() + seconds
        try:
            while time.time() < deadline:
                if self.ser.readline().decode(errors="ignore").strip() == "READY":
                    return True
            return False
        finally:
            self.ser.timeout = 10

    def _configure(self):
        """Send the trigger settings from aim.json (the Nano forgets them when it reboots)."""
        trig = {**TRIGGER_DEFAULTS, **self.aim.get("trigger", {})}
        self._send_once(f"C{trig['rest']},{trig['fire']},{trig['hold_ms']}")

    def _send_once(self, cmd):
        self.ser.write((cmd + "\n").encode())
        return self.ser.readline().decode(errors="ignore").strip()

    def send(self, cmd):
        reply = self._send_once(cmd)
        if reply == "READY":
            # The Nano rebooted mid-command - almost always a servo power dip.
            # Restore its settings and try the command once more.
            print(f"WARNING: Nano rebooted during {cmd!r} (servo power dip?). Retrying.", flush=True)
            self._configure()
            reply = self._send_once(cmd)
        if not reply.startswith("OK"):
            raise RuntimeError(f"{cmd!r} -> {reply or 'no reply (timeout)'}")
        return reply

    def pose(self):
        pan, tilt = self.send("?").split()[1].split(",")
        return int(pan), int(tilt)

    def move(self, pan, tilt):
        return self.send(f"A{int(pan)},{int(tilt)}")

    def safe(self):
        """Rules: point down at the floor in front of the board (aim.json "safe", else firmware default)."""
        if "safe" in self.aim:
            return self.move(*self.aim["safe"])
        return self.send("Z")

    def home(self):
        if "home" in self.aim:
            return self.move(*self.aim["home"])
        return self.send("H")

    def aim_point(self, cell):
        """(pan, tilt) for cell 1-9. Uses the saved point if there is one; otherwise
        interpolates from the 4 corner cells (1, 3, 7, 9), so a quick calibration
        only needs the corners."""
        key = str(cell)
        if key in self.aim:
            return self.aim[key]
        if not all(str(c) in self.aim for c in (1, 3, 7, 9)):
            raise KeyError(f"Cell {cell} not calibrated, and corners 1/3/7/9 aren't all saved. Run calibrate_aim.py.")
        u, v = ((cell - 1) % 3) / 2, ((cell - 1) // 3) / 2  # 0, 0.5 or 1 across / down
        tl, tr, bl, br = (self.aim[str(c)] for c in (1, 3, 7, 9))
        return [round((1 - u) * (1 - v) * tl[i] + u * (1 - v) * tr[i] + (1 - u) * v * bl[i] + u * v * br[i])
                for i in range(2)]

    def aim_cell(self, cell):
        """Aim at cell 1-9 (1 = top-left, 9 = bottom-right) using aim.json."""
        return self.move(*self.aim_point(cell))

    def fire(self):
        return self.send("F")

    def close(self):
        self.ser.close()


if __name__ == "__main__":
    t = Turret(sys.argv[1] if len(sys.argv) > 1 else None)
    print("Connected. Pose:", t.pose())
    for pan, tilt in [(60, 90), (120, 90), (90, 60), (90, 120), (90, 90)]:
        print(f"Moving to pan={pan} tilt={tilt}:", t.move(pan, tilt))
        time.sleep(0.5)
    if input("Test the trigger servo? (gun UNLOADED) [y/N] ").lower() == "y":
        print(t.fire())
    t.close()
    print("Self-test done.")
