"""Turn a servo off (limp) so it can be rotated by hand.

    python3 servo_off.py          # trigger servo (channel 3)
    python3 servo_off.py 1        # pan
    python3 servo_off.py all      # every servo - the turret will sag under its own weight

The servo stays off after this script exits. It powers back up the next time
any script connects (that resets the Nano) or the Nano is power-cycled.
"""

import sys

from turret import Turret


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "3"
    t = Turret(configure=False)  # don't move the trigger on connect
    if arg == "all":
        print(t.send("R"))
    else:
        print(t.send(f"R{int(arg)}"))
    t.close()
    print(f"Servo {'s' if arg == 'all' else arg} off - you can turn it by hand now.")


if __name__ == "__main__":
    main()
