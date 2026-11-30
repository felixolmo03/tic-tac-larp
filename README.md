# Tic-Tac-LARP: autonomous tic-tac-toe Nerf turret

A pan/tilt Nerf turret that reads a physical tic-tac-toe board with a webcam,
chooses its move with minimax and shoots a foam dart at that square. The only
input during a match is one press of the turn button (SPACE).

## Hardware

| Part | Connection |
|---|---|
| Laptop (macOS, Python 3) | Runs vision, game logic and logging; USB to the Nano and the webcam |
| Arduino Nano (clone, CH340) | USB serial at 115200 baud; firmware in `arduino/turret/turret.ino` |
| PCA9685 servo driver | Nano A4 to SDA, A5 to SCL, 5V to VCC, GND to GND |
| Servo power | Separate 5-6 V supply to the PCA9685 blue screw terminal (V+ / GND) |
| Servos | Channel 1 = pan, channel 2 = tilt, channel 3 = trigger (MG996R) |
| USB webcam | Mounted on the turret, upside down (frames are rotated 180 degrees in software) |
| Emergency stop | Physical switch that cuts power to the blaster/servos |

## Setup

```bash
pip3 install -r requirements.txt          # pyserial, opencv-python, numpy (torch only for the optional CNN)
brew install arduino-cli
arduino-cli core install arduino:avr
arduino-cli lib install "Adafruit PWM Servo Driver Library"
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328old arduino/turret
arduino-cli upload  --fqbn arduino:avr:nano:cpu=atmega328old -p /dev/cu.usbserial-XXXX arduino/turret
```

macOS: allow your terminal app to use the camera (System Settings > Privacy & Security > Camera).

## Calibration (configuration files only)

All tunable values live in two JSON files, so they can be adjusted during the
competition calibration period without changing code.

1. **Aim:** run `python3 calibrate_aim.py` (arrow keys move the turret; the camera window shows the view).
   - `z`: save the **SAFE** pose (pointing down at the floor).
   - `0`: save the **HOME** pose (the whole board is in view).
   - **Gun sight:** aim at square 5, press `a` then `f` to fire one test dart, and click where it hit in the camera window.
     The camera moves with the barrel, so darts always land on that green circle.
   - `1`-`9`: put the green circle on each square's center and save it. Saving only 1, 3, 7 and 9 is enough; the other squares are interpolated.
   - Saved to `aim.json`. Optional `"trigger": {"rest": 210, "fire": -30, "hold_ms": 800}` there sets the trigger servo.
2. **Board:** run `python3 calibrate_board.py --camera 0`. The turret goes HOME; click the board's 4 outer corners, press `o` to rotate the numbering if needed, then `s`.
   Saved to `board.json`. Detection thresholds can be overridden under `"detect"` (see `DEFAULTS` in `detect.py`).
3. **Check:** run `python3 detect.py` to see a live view of the detected cells and X/O reads.

## Running a match

```bash
python3 larp.py --me x        # or --me o, or leave it out to work our symbol out each game
python3 larp.py --dry-run     # everything except pulling the trigger
```

- On start-up the turret goes to the SAFE pose.
- Press **SPACE once per turn**. Extra presses during a turn are ignored.
- Each turn: go HOME, read the board until 5 identical reads, choose the move, aim, fire exactly one dart, return HOME.
- It never fires after 55 s, so a late shot can't land in the other team's 60 s turn.
- If the camera disconnects, the turret goes to SAFE and waits for it to come back.
- Ctrl+C or any error sends the turret to SAFE.

## How it works

| File | Role |
|---|---|
| `larp.py` | Main loop: turn button, turn timing, live overlay window, safety and logging |
| `detect.py` | Board reading with classical OpenCV, no training (details below) |
| `game.py` | Rules plus minimax with fastest-win tie-breaks; tested against every possible game (`test_game.py`) |
| `turret.py` | Serial client for the Nano: move, aim at a square (with corner interpolation), fire, safe |
| `vision.py` | Camera capture, perspective warp, shared geometry |
| `arduino/turret/turret.ino` | Firmware: smooth pan/tilt, trigger, safe pose on boot, PCA9685 I2C check |
| `calibrate_aim.py`, `calibrate_board.py` | Calibration tools that write `aim.json` and `board.json` |
| `servo_test.py`, `trigger_tune.py`, `burst_test.py` | Hardware bring-up tools |
| `collect.py`, `train.py`, `classifier.py` | An earlier CNN approach, kept as a backup |

**Board reading (`detect.py`):** the camera rides on the turret, so the board
never sits in exactly the same place twice. Every frame, the board area is
warped with some slack around it, and the 2 horizontal and 2 vertical tape
lines are found as long straight runs of tape color, so the cells follow the
board as it moves. In each cell, a pixel counts as part of a piece if it isn't
wood-colored and isn't dark (that ignores knots and nails). The biggest blob is
then classified:

- **empty:** the blob is too small.
- **X:** the center of the blob is solid, where the two arms cross.
- **O:** the blob encloses a hole.

On our 126 labeled practice photos this read 97% of cells correctly, and every
cell outside the two top corners correctly (those photos had the board cut off
at the edge).

## Logs

`logs/turns_<time>.jsonl` has one line per event. A turn's lines record the
board seen, our symbol, the move chosen, whether the read was stable and the
time to fire. `logs/images_<time>/turnNNN.jpg` is the annotated board read for
each turn.
