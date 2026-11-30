# Tic-Tac-LARP: autonomous tic-tac-toe Nerf turret

A pan/tilt Nerf turret that reads a physical tic-tac-toe board with a webcam, picks its move
with minimax, and steers its camera-sight onto the chosen square before firing one dart. It
works from wherever it is placed (any angle up to ~45 degrees, roughly 1-4 m away). The only
input during a match is one press of the turn button (SPACE).

## Hardware

| Part | Connection |
|---|---|
| Laptop (macOS, Python 3) | Runs vision, game logic, logging; USB to the Nano and the webcam |
| Arduino Nano (clone, CH340) | USB serial 115200 baud; firmware `arduino/turret/turret.ino` (v2: half-degree aiming) |
| PCA9685 servo driver | Nano A4 to SDA, A5 to SCL, 5V to VCC, GND to GND |
| Servo power | Separate 5-6 V supply to the PCA9685 blue screw terminal (V+ / GND) |
| Servos (MG996R) | Channel 1 = pan, 2 = tilt, 3 = trigger |
| USB webcam | On the turret (moves with the barrel), mounted upside down (rotated in software) |
| Emergency stop | Physical switch that cuts power to the blaster/servos |

## Setup

```bash
pip3 install -r requirements.txt          # pyserial, opencv-python, numpy (torch only for the old CNN)
brew install arduino-cli
arduino-cli core install arduino:avr
arduino-cli lib install "Adafruit PWM Servo Driver Library"
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328old arduino/turret
arduino-cli upload  --fqbn arduino:avr:nano:cpu=atmega328old -p /dev/cu.usbserial-XXXX arduino/turret
```

macOS: allow your terminal app to use the camera (System Settings > Privacy & Security > Camera).

Trigger settings live in `aim.json` (`"trigger": {"rest": 100, "fire": 190, "hold_ms": 400}`);
test with `python3 shoot.py`.

## Practice: teach it where the darts land (`autoaim.py`)

```bash
python3 autoaim.py
```
Keys go to the camera window ("auto-aim"):

| Key | Action |
|---|---|
| arrows / i j k l, `+` `-` | steer the turret (step size) until the board is in view. X/O is read live. |
| `c` | calibrate here: measures the servos, HOME = this framing |
| `d` | optional: type a tape-measured distance so the display shows true meters (not needed for aiming) |
| `o` | optional: barrel position vs the lens in cm, `right,below` (ruler) - better accuracy at other distances |
| `5` `a` `f` | aim at square 5, arm, fire. A frame-by-frame **replay** opens: step with `,` `.` (or arrows) and **click where the dart hit** (ESC = skip) |
| `1`-`9`, `h` | aim at a square / go HOME |
| `m` | click mode: PRACTICE (adds to the fit) / COMPETITION (one correction at the actual position) |
| `u` / `x` / `r` | undo last shot / clear practice shots / reset competition correction |
| `s`, `q` | save the frame to `logs/` / quit |

**Practice plan** (simulation: this matters more than anything else for accuracy):
shoot at **several distances, including the competition distance (2.4 m / 8 ft)**, e.g. 3 shots
each at 1 m, 2 m and 2.4 m. Shots at a single distance can't separate parallax from drop,
and extrapolating from 1 m to 2.4 m was off by ~2/3 of a square in testing; with the plan
above it was ~1/5 of a square (dart scatter limited). After moving the turret: arrows, `c`,
then shoot. No tape measure is needed: distances come from the board's size in the image with
one fixed camera setting, so they are consistent between practice and competition, which is
all the aim model needs.

## Competition (only the turn button may be touched)

1. Place the turret facing the board and start: `python3 larp.py --auto --me x`
   (`--me o` if the coin toss made you O; leave `--me` out to work it out each game).
2. Step back. With no keys, it finds the board (sweeping nearest-first from where it was
   during practice), measures its servos, saves HOME and goes to SAFE (pointing at the floor).
   If it can't find the board, the first SPACE searches again inside that turn.
3. SPACE once per turn. Each turn: HOME, read the board (5 identical reads), choose a move
   (minimax), steer onto the square, fire one dart, back HOME. Never fires after 55 s.

Where the darts land comes only from the practice shots stored in `aim.json` (recorded
beforehand with `autoaim.py`), so practice at the competition distance matters.
`python3 larp.py --auto --menu` keeps the practice menu (arrows, c, ENTER) for testing.

Rules handled: one press per turn (extra presses dropped), exactly one dart, SAFE on start-up
and on stop, camera disconnect -> SAFE and wait, every turn logged, no input but SPACE.

## How it works

| File | Role |
|---|---|
| `larp.py` | Match program: turn button, timing, live window, safety, logging |
| `autoaim.py` | Board finding, distance, servo self-calibration, visual servoing, sight model, practice tool |
| `detect.py` | Color masks and X / O / empty per square |
| `game.py` | Rules + minimax (never loses: checked against every possible game in `test_game.py`) |
| `turret.py` | Serial client: move (half-degree with firmware v2), fire, safe |
| `vision.py` | `Camera`: threaded reader that always returns the newest frame |
| `arduino/turret/turret.ino` | Firmware: smooth half-degree pan/tilt, trigger fire-then-limp, SAFE on boot |
| `shoot.py`, `servo3_jog.py`, `servo_off.py`, `hold_test.py`, `trigger_tune.py`, `servo_test.py` | Hardware tools |
| `calibrate_aim.py`, `calibrate_board.py`, `detect.py` main | Older fixed-aim mode (`larp.py` without `--auto`) |

**Board reading.** Colors are separated by *chroma* (saturation x value): the wood is tan at
any saturation, the grid tape is dull blue (chroma ~30), the markers are vivid (chroma ~90),
the background is dark (~10). Tape counts only near wood and away from the markers' blurred
edges. Straight tape segments (Hough) give candidate lines; every 2x2 combination is scored
(tape along the 4 lines, wood/markers inside the squares, no tape on the outer edge), the best
few are snapped onto the tape (27 samples per line, nearest tape run, robust line fit). The 4
crossings define a homography to the board, so every square is located at any angle. Per
square: empty if the biggest marker blob is small; X if its center is filled (the arms
cross); O if it encloses a hole. On real competition-board frames (screenshots) this read every
square correctly at simulated 1-3.8 m, with the grid consistent to 1-11% of a square.

**Distance.** The middle square's 4 corners + the camera focal length give the 3D pose
(`cv2.solvePnP`, IPPE planar method), so distance is right even at an angle.

**Self-calibration.** The image Jacobian J (pixels per degree of pan/tilt) is measured by
nudging each servo +/-5 degrees (central differences cancel gear backlash) on frames taken
after the move settled, with sanity checks that refuse a bad measurement. A bad J was the
cause of earlier "random" behaviour: stale webcam frames and switching between the two boards
in view. Now frames come from a threaded newest-frame reader and the board is tracked.

**Aiming (uncalibrated visual servoing).** The camera moves with the barrel, so the dart lands
at a fixed image point (the sight). Steer: error = sight - square center (median of 3 fresh
frames), turn by J^-1 * error, repeat. After every move of 2+ degrees J is corrected with a
Broyden rank-one update (Jagersand 1997), so even a 40% wrong J converges. In simulation on the
real frames (servo backlash, image noise) every square was hit within ~5-20% of a square of the
sight at 1 m and 2.4 m.

**Sight model.** Per image axis, sight(d) = A + B/d + C*d: A = camera/barrel angle, B/d =
parallax (camera beside the barrel), C*d = dart drop (~ f g / 2v^2). Weighted least squares
over practice shots with physics priors (B from the ruler offset if given; C from dart speed
`dart_speed_mps`, default 18 m/s), so few shots still extrapolate sensibly. A competition test
shot adds a fixed correction at the actual position. The replay maps the clicked hit through
the board's homography, so camera shake during firing doesn't skew it.

**Tuning without code changes.** Every detection threshold can be overridden in `board.json`
under `"detect"` (see `DEFAULTS` in `detect.py`); aim settings live in `aim.json`.

## Logs

`logs/turns_<time>.jsonl`: one line per event - board seen, our symbol, move, aim error,
distance, time to fire. `logs/images_<time>/turnNNN.jpg` (annotated) and `turnNNN_raw.jpg`.

## References

- Image-based uncalibrated visual servoing with Broyden Jacobian updates: M. Jagersand et al.,
  "Experimental Evaluation of Uncalibrated Visual Servoing for Precision Manipulation", ICRA 1997;
  overview: https://webdocs.cs.ualberta.ca/~vis/robotics/uncalib/uncalibvs.htm
- Stale frames from webcam buffering and the background-reader fix:
  https://forum.opencv.org/t/delay-in-videocapture-because-of-buffer/2755
- Planar pose (IPPE): OpenCV `solvePnP` with `SOLVEPNP_IPPE` (Collins & Bartoli 2014).
- Typical Nerf dart speeds (prior for drop): https://outofdarts.com/blogs/news/nerf-by-numbers-how-we-test-blaster-performance
