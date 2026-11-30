"""Test firing by holding the trigger servo at full pull for several seconds.

The servo pushes as hard as it can the whole time it's held against the trigger,
so a slow-giving trigger can still break.

    python3 hold_test.py                    # rest 210, pull to -30, hold 6 s, once
    python3 hold_test.py --hold 4           # shorter hold
    python3 hold_test.py --repeat 3         # 3 attempts, with a cool-down between them
    python3 hold_test.py --rest 190 --fire -10

Stall warning: a servo held against something draws its stall current (~2.5 A for an
MG996R) and heats up. If it gets too hot to touch, stop and let it cool.

Load ONE dart, point the turret at the board, safety glasses on.
"""

import argparse
import time

from turret import AIM_FILE, Turret

CH_TRIGGER = 3


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rest", type=int, default=210, help="rest angle (210 = furthest clockwise allowed)")
    ap.add_argument("--fire", type=int, default=-30, help="pull angle (-30 = furthest counterclockwise allowed)")
    ap.add_argument("--hold", type=float, default=6.0, help="seconds to hold the pull")
    ap.add_argument("--repeat", type=int, default=1, help="number of attempts")
    ap.add_argument("--cooldown", type=float, default=5.0, help="seconds of rest between attempts")
    a = ap.parse_args()

    t = Turret()
    t.send(f"S{CH_TRIGGER},{a.rest}")
    stamp(f"Trigger at rest ({a.rest}). Starting in 3 s - keep clear of the line of fire.")
    time.sleep(3)

    for attempt in range(1, a.repeat + 1):
        stamp(f"Attempt {attempt}: PULL -> {a.fire}, holding {a.hold:.0f} s")
        start = time.time()
        t.send(f"S{CH_TRIGGER},{a.fire}")
        while time.time() - start < a.hold:
            time.sleep(1)
            stamp(f"  holding... {time.time() - start:.0f}/{a.hold:.0f} s")
        t.send(f"S{CH_TRIGGER},{a.rest}")
        stamp(f"Attempt {attempt}: released -> {a.rest}")
        fired = input("Did it fire (y/n)? ").strip().lower() == "y"
        if fired:
            hold_ms = int(a.hold * 1000)
            print(f'\nWorks. To use this in matches, add to {AIM_FILE.name}:\n'
                  f'  "trigger": {{"rest": {a.rest}, "fire": {a.fire}, "hold_ms": {hold_ms}}}')
            break
        if attempt < a.repeat:
            stamp(f"Cooling down {a.cooldown:.0f} s...")
            time.sleep(a.cooldown)
    else:
        print("\nDidn't fire. Try: horn hole closer to the servo center, a straighter pull on the\n"
              "trigger, or a 6 V / 3 A+ servo supply. A longer hold won't help if the servo has stopped moving.")
    t.close()


if __name__ == "__main__":
    main()
