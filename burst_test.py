"""Hammer the trigger: one full-power pull, then extra bursts.

Each burst pulls the horn back off the trigger, then slams it toward the fire
angle at full speed, so it hits the trigger with momentum instead of only
pushing on it. The fire angle is set far past the trigger so the servo drives
at full power the whole way.

    python3 burst_test.py                # max clockwise rest, then 3 max-counterclockwise pulls 0.75 s apart
    python3 burst_test.py --no-back      # don't pull back between pulls, just re-send max counterclockwise
    python3 burst_test.py --back 60      # pull back only to 60 between pulls

GUN UNLOADED until it fires reliably.
"""

import argparse
import time

from turret import Turret

CH_TRIGGER = 3


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rest", type=int, default=210, help="start angle; 210 is the furthest clockwise allowed")
    ap.add_argument("--fire", type=int, default=-30,
                    help="target far past the trigger; -30 is the furthest counterclockwise allowed")
    ap.add_argument("--back", type=int, default=None,
                    help="angle to retreat to between bursts (default: all the way to --rest)")
    ap.add_argument("--bursts", type=int, default=2, help="extra bursts after the first pull")
    ap.add_argument("--no-back", action="store_true", help="stay at the fire angle between pulls")
    ap.add_argument("--hold", type=int, default=750, help="ms to wait between pulls")
    ap.add_argument("--gap", type=int, default=200, help="ms to let the horn travel back before re-slamming")
    a = ap.parse_args()
    back = a.rest if a.back is None else a.back

    t = Turret()
    t.send(f"S{CH_TRIGGER},{a.rest}")
    stamp(f"At rest {a.rest}. Fire target {a.fire}. Firing in 2 s...")
    time.sleep(2)

    for i in range(1 + a.bursts):
        stamp(f"Pull {i + 1}: slam -> {a.fire}")
        t.send(f"S{CH_TRIGGER},{a.fire}")
        time.sleep(a.hold / 1000)
        if i < a.bursts and not a.no_back:
            stamp(f"Pull {i + 1}: back off -> {back}")
            t.send(f"S{CH_TRIGGER},{back}")
            time.sleep(a.gap / 1000)

    stamp(f"Return to rest {a.rest}")
    t.send(f"S{CH_TRIGGER},{a.rest}")
    t.close()

    if input("Did it fire (y/n)? ").strip().lower() != "y":
        print("Try: a bigger run-up (--rest further clockwise), the horn on a hole closer to the\n"
              "center (more force), or a 6V / 3A+ servo supply.")


if __name__ == "__main__":
    main()
