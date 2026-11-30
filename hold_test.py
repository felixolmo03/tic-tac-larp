"""Test firing: push the trigger servo CLOCKWISE (toward 160) at full force and hold.

It pushes straight from where the servo is (the Nano reset on connect leaves it at 90).
The gun fires around 145-150 (found with servo3_jog.py). After the hold it lets go (back to --release)
so the servo isn't left stalled against the trigger.

    python3 hold_test.py                 # push to 160, hold 6 s
    python3 hold_test.py --hold 3
    python3 hold_test.py --repeat 3      # 3 attempts, with a cool-down between them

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
    ap.add_argument("--release", type=int, default=90,
                    help="angle to let go to after the hold (default 90 = where the servo starts)")
    ap.add_argument("--fire", type=int, default=160, help="push angle (the gun fires around 145-150)")
    ap.add_argument("--hold", type=float, default=6.0, help="seconds to hold the pull")
    ap.add_argument("--repeat", type=int, default=1, help="number of attempts")
    ap.add_argument("--cooldown", type=float, default=5.0, help="seconds of rest between attempts")
    a = ap.parse_args()

    t = Turret(configure=False)  # don't move the trigger on connect
    stamp(f"Pushing to {a.fire} in 3 s - keep clear of the line of fire.")
    time.sleep(3)

    for attempt in range(1, a.repeat + 1):
        stamp(f"Attempt {attempt}: PUSH -> {a.fire}, holding {a.hold:.0f} s")
        start = time.time()
        t.send(f"S{CH_TRIGGER},{a.fire}")
        while time.time() - start < a.hold:
            time.sleep(1)
            stamp(f"  holding... {time.time() - start:.0f}/{a.hold:.0f} s")
        t.send(f"S{CH_TRIGGER},{a.release}")
        time.sleep(0.4)
        t.send(f"R{CH_TRIGGER}")  # go limp: no pressure left on the gun
        stamp(f"Attempt {attempt}: released -> {a.release}, servo limp")
        fired = input("Did it fire (y/n)? ").strip().lower() == "y"
        if fired:
            hold_ms = int(a.hold * 1000)
            print(f'\nWorks. To use this in matches, add to {AIM_FILE.name}:\n'
                  f'  "trigger": {{"rest": {a.release}, "fire": {a.fire}, "hold_ms": {hold_ms}}}')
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
