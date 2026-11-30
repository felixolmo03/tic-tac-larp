"""Find servo angles that fire the gun reliably (no re-upload needed).

    python3 trigger_tune.py               # trigger servo (channel 3)
    python3 trigger_tune.py --channel 1   # test on another servo (1 = pan, 2 = tilt)

Type commands at the prompt:
  <deg>              move the servo to that angle and hold it there
  r <deg>            set REST angle (servo sits here between shots)
  f <deg>            set FIRE angle (servo pulls to here)
  h <ms>             set how long to hold the pull
  fire               do a full shot: rest -> fire -> hold -> rest
  find               step the servo out to its real end stops and use them as rest/fire
  q                  quit and print the values to use
"""

import argparse
import time

from turret import Turret

STEP = 5
BACKOFF = 3  # stay this many degrees inside a hard stop so the servo doesn't stall-buzz at rest


def find_stop(t, ch, start, direction, name):
    """Step the servo one way until the user says it stopped moving."""
    deg = start
    print(f"\nFinding the {name} limit. Press ENTER to step {STEP} deg further,")
    print("or type s + ENTER as soon as the servo STOPS MOVING or starts BUZZING.")
    while -30 <= deg + direction * STEP <= 210:
        deg += direction * STEP
        t.send(f"S{ch},{deg}")
        if input(f"  at {deg} deg > ").strip().lower() == "s":
            deg -= direction * STEP  # last step didn't move it, so the stop is behind us
            break
    else:
        print("  Reached the safe pulse limit.")
    deg -= direction * BACKOFF
    t.send(f"S{ch},{deg}")
    print(f"  {name} limit = {deg} deg")
    return deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", type=int, default=3, help="PCA9685 channel to drive (3 = trigger, 1 = pan, 2 = tilt)")
    a = ap.parse_args()
    ch = a.channel
    if ch != 3:
        print(f"Driving channel {ch}. That servo is part of the turret: it will swing the whole turret.\n"
              f"Keep the gun unloaded and clear, or take the servo off the turret first.")

    t = Turret()
    rest, fire, hold = 90, 30, 300
    t.send(f"S{ch},{rest}")
    print(__doc__)
    while True:
        print(f"channel={ch}  rest={rest}  fire={fire}  hold={hold}ms")
        cmd = input("> ").strip().lower().split()
        if not cmd:
            continue
        try:
            if cmd[0] == "q":
                break
            elif cmd[0] == "find":
                print("Disconnect the trigger linkage (or take the horn off) first, so you find the SERVO's limits.")
                input("Press ENTER when ready...")
                fire = find_stop(t, ch, 90, -1, "counterclockwise (FIRE)")
                rest = find_stop(t, ch, 90, +1, "clockwise (REST)")
                print(f"Servo range: {rest - fire} deg. Servo is at REST: attach the horn so it sits "
                      f"just touching the trigger (trigger fully out).")
            elif cmd[0] == "fire":
                # Done here with direct moves (not the firmware's F) so it works on any channel.
                t.send(f"S{ch},{fire}")
                time.sleep(hold / 1000)
                t.send(f"S{ch},{rest}")
                print("OK fired")
            elif cmd[0] in ("r", "f", "h"):
                val = int(cmd[1])
                if cmd[0] == "r":
                    rest = val
                    t.send(f"S{ch},{rest}")
                elif cmd[0] == "f":
                    fire = val
                else:
                    hold = val
            else:
                print(t.send(f"S{ch},{int(cmd[0])}"))
        except (ValueError, IndexError):
            print("Didn't understand that. See the list above.")
        except RuntimeError as e:
            print("Error:", e)
    t.close()
    print(f'\nTo use these for firing, add to aim.json:\n'
          f'  "trigger": {{"rest": {rest}, "fire": {fire}, "hold_ms": {hold}}}')
    if ch != 3:
        print("(Firing always uses channel 3. Plug this servo into channel 3 to use it as the trigger.)")


if __name__ == "__main__":
    main()
