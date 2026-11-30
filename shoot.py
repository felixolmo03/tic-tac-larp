"""Fire the gun once with the trigger servo. No camera, no aiming.

    python3 shoot.py              # press ENTER to fire, using aim.json "trigger" settings
    python3 shoot.py --fire 170   # try a different fire angle without editing aim.json

Fires exactly like larp.py does: trigger servo rest -> fire angle -> hold -> rest.
Load ONE dart, point the turret at the board, safety glasses on.
"""

import argparse

from turret import TRIGGER_DEFAULTS, Turret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rest", type=int, default=None, help="rest angle (default: aim.json)")
    ap.add_argument("--fire", type=int, default=None, help="fire angle (default: aim.json)")
    ap.add_argument("--hold", type=int, default=None, help="hold time in ms (default: aim.json)")
    a = ap.parse_args()

    t = Turret()  # connecting moves the trigger to its rest angle
    trig = {**TRIGGER_DEFAULTS, **t.aim.get("trigger", {})}
    rest = trig["rest"] if a.rest is None else a.rest
    fire = trig["fire"] if a.fire is None else a.fire
    hold = trig["hold_ms"] if a.hold is None else a.hold
    t.send(f"C{rest},{fire},{hold}")  # trigger back at rest, ready

    print(f"Trigger: rest {rest} -> fire {fire}, hold {hold} ms")
    try:
        while True:
            if input("Press ENTER to fire (q + ENTER to quit): ").strip().lower() == "q":
                break
            print(t.fire())
    finally:
        t.close()


if __name__ == "__main__":
    main()
