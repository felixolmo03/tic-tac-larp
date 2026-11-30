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
# Trigger defaults: the gun fires when the arm turns CLOCKWISE (higher angle) past ~150.
# Rest at 100 (arm clear of the trigger), fire at 160 (a margin past the break point).
# Override in aim.json:  "trigger": {"rest": 100, "fire": 160, "hold_ms": 600}
TRIGGER_DEFAULTS = {"rest": 100, "fire": 150, "hold_ms": 600}


def find_port():
    """Return the first serial port that looks like an Arduino Nano (CH340 or FTDI)."""
    for p in list_ports.comports():
        desc = f"{p.device} {p.description} {p.manufacturer}".lower()
        if any(k in desc for k in ("usbserial", "wchusbserial", "ch340", "ch34", "ftdi", "arduino", "usbmodem")):
            return p.device
    ports = [p.device for p in list_ports.comports()]
    raise RuntimeError(f"No Arduino found. Ports seen: {ports}. Is the Nano plugged in?")


def estimate_aim(aim, cell):
    """Estimate (pan, tilt) for an unsaved cell from the shot-tested ones.

    Rules allow only 5 test shots, so we calibrate the 4 corners (1, 3, 7, 9) and the
    center (5) and estimate the rest. With x, y = -1/0/+1 across/down the board, each
    of pan and tilt is fitted as
        f = a + b*x + c*y + d*x*y + e*(x^2 + y^2)
    which passes exactly through all 5 tested points. The e term is the curve of the
    pan/tilt mount (how far the center sits from the average of the corners); edge
    squares get half of it. Without square 5 it falls back to plain bilinear (e = 0).
    """
    if not all(str(c) in aim for c in (1, 3, 7, 9)):
        raise KeyError(f"Cell {cell} not calibrated, and corners 1/3/7/9 aren't all saved. Run calibrate_aim.py.")
    x, y = (cell - 1) % 3 - 1, (cell - 1) // 3 - 1
    tl, tr, bl, br = (aim[str(c)] for c in (1, 3, 7, 9))
    out = []
    for i in range(2):
        corner_avg = (tl[i] + tr[i] + bl[i] + br[i]) / 4
        center = aim["5"][i] if "5" in aim else corner_avg
        e = (corner_avg - center) / 2
        b = (tr[i] + br[i] - tl[i] - bl[i]) / 4
        c = (bl[i] + br[i] - tl[i] - tr[i]) / 4
        d = (tl[i] + br[i] - tr[i] - bl[i]) / 4
        out.append(round(center + b * x + c * y + d * x * y + e * (x * x + y * y)))
    return out


class Turret:
    def __init__(self, port=None, baud=115200, configure=True):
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
        # Firmware v2 aims in tenths of a degree (real resolution 0.5 deg); older firmware
        # only takes whole degrees. Everything below works with either.
        self.fine = self._send_once("V").startswith("OK v2")
        self.step = 0.5 if self.fine else 1.0
        if configure:  # configure=False leaves the trigger servo where the firmware booted it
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
        """Send the trigger settings from aim.json (the Nano forgets them when it reboots).
        This doesn't move the trigger servo."""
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
        """Current (pan, tilt) in degrees (floats with firmware v2, whole numbers otherwise)."""
        if self.fine:
            pan, tilt = self.send("Q").split()[1].split(",")
            return int(pan) / 10, int(tilt) / 10
        pan, tilt = self.send("?").split()[1].split(",")
        return int(pan), int(tilt)

    def move(self, pan, tilt):
        """Move to (pan, tilt) degrees. Returns after the firmware has finished moving."""
        if self.fine:
            return self.send(f"B{int(round(pan * 10))},{int(round(tilt * 10))}")
        return self.send(f"A{int(round(pan))},{int(round(tilt))}")

    def safe(self):
        """Rules: point down at the floor in front of the board. aim.json "safe" if set;
        otherwise the lowest tilt (20 = pointing down) at the HOME pan."""
        if "safe" in self.aim:
            return self.move(*self.aim["safe"])
        if "home" in self.aim:
            return self.move(self.aim["home"][0], 20)
        return self.send("Z")

    def home(self):
        if "home" in self.aim:
            return self.move(*self.aim["home"])
        return self.send("H")

    def aim_point(self, cell):
        """(pan, tilt) for cell 1-9: the saved point if there is one, otherwise estimated."""
        key = str(cell)
        if key in self.aim:
            return self.aim[key]
        return estimate_aim(self.aim, cell)

    def aim_cell(self, cell):
        """Aim at cell 1-9 (1 = top-left, 9 = bottom-right) using aim.json."""
        return self.move(*self.aim_point(cell))

    def fire(self):
        # Re-send the trigger settings first: if the Nano rebooted since connecting
        # (power dip), it would otherwise fire with its built-in defaults.
        self._configure()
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
