// Tic-Tac-Toe turret firmware: Arduino Nano + PCA9685.
// Listens on USB serial (115200 baud) for one command per line and replies
// "OK ..." or "ERR ...". All game/vision logic lives on the laptop.
//
// Commands:
//   P<deg>          move pan servo to angle (smoothly)
//   T<deg>          move tilt servo to angle (smoothly)
//   A<pan>,<tilt>   move pan and tilt together (whole degrees)
//   B<pan10>,<tilt10>  move pan and tilt in TENTHS of a degree (servo resolution is 0.5 deg)
//   S<ch>,<deg>     set any PCA9685 channel directly (for testing)
//   F               fire: push trigger, hold, back to rest, then go limp
//   C<r>,<f>,<ms>   set trigger rest angle, fire angle, hold time (doesn't move the servo)
//   H               go to home pose
//   Z               go to SAFE pose (pointing at the floor in front of the board)
//   ?               report current pan/tilt (whole degrees)
//   Q               report current pan/tilt in tenths of a degree
//   V               firmware version ("OK v2" = supports B and Q)
//   I               check the PCA9685 answers on I2C
//   R<ch>           release (go limp) one channel; R alone releases all
//
// Requires the "Adafruit PWM Servo Driver Library" (Library Manager).

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

// ---- Channels on the PCA9685 ----
const uint8_t CH_PAN = 1;      // left/right
const uint8_t CH_TILT = 2;     // up/down
const uint8_t CH_TRIGGER = 3;  // fires the gun

// ---- Servo pulse range in PCA9685 ticks (4096 per 20 ms period at 50 Hz). ----
// 120-480 is the safe range verified on the MG996R in mg996r_test.
// If a servo buzzes or strains at 0 or 180, narrow this range.
const int SERVOMIN = 120;  // 0 degrees
const int SERVOMAX = 480;  // 180 degrees
// Angles outside 0-180 are allowed (the trigger uses them to get every last
// degree of travel), but the pulse is never allowed outside 500-2500 us.
const int TICKS_HARD_MIN = 102;  // ~500 us
const int TICKS_HARD_MAX = 512;  // ~2500 us
const int DEG_HARD_MIN = -30, DEG_HARD_MAX = 210;

// ---- Safe travel limits (degrees). Tighten once the turret is built so it
// can't hit its own frame or pull on the camera cable. ----
const int PAN_MIN = 0, PAN_MAX = 180;
const int TILT_MIN = 20, TILT_MAX = 160;

// ---- Home pose: camera sees the whole board. Set from calibrate_aim.py. ----
int HOME_PAN = 90;
int HOME_TILT = 90;

// ---- SAFE pose (rules: on start-up and e-stop, point down at the floor in front
// of the board). The turret boots here. The laptop re-sends the exact safe pose
// from aim.json ("safe") right after connecting, so tune it there. ----
const int SAFE_PAN = 90;
const int SAFE_TILT = 20;   // lowest tilt = pointing down at the floor

// ---- Trigger defaults. Tune live with "C<rest>,<fire>,<holdms>" (trigger_tune.py), then copy the winners here. ----
int triggerRest = 100;  // gun fires when the arm turns CLOCKWISE (higher angle)
int triggerFire = 150;
int triggerHoldMs = 300;

// Delay per 1-degree step when moving; higher = slower and less jerky.
const int STEP_MS = 8;

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);
// Pan/tilt are tracked in TENTHS of a degree so the laptop can aim in half-degree steps
// (the PCA9685 gives 2 pulse ticks per degree, so 0.5 deg is the finest real step).
int panD = SAFE_PAN * 10;   // boot straight into the safe pose
int tiltD = SAFE_TILT * 10;
char line[32];
uint8_t lineLen = 0;

void writeServo(uint8_t ch, int deg) {
  long ticks = map(deg, 0, 180, SERVOMIN, SERVOMAX);
  pwm.setPWM(ch, 0, constrain(ticks, TICKS_HARD_MIN, TICKS_HARD_MAX));
}

// Same, with the angle in tenths of a degree (rounded to the nearest pulse tick).
void writeServoD(uint8_t ch, int deg10) {
  long ticks = SERVOMIN + ((long)deg10 * (SERVOMAX - SERVOMIN) + 900) / 1800;
  pwm.setPWM(ch, 0, constrain(ticks, TICKS_HARD_MIN, TICKS_HARD_MAX));
}

// Move pan and tilt together (tenths of a degree), one degree per step so the gun
// doesn't jerk, then the last fraction.
void moveToD(int pan10, int tilt10) {
  pan10 = constrain(pan10, PAN_MIN * 10, PAN_MAX * 10);
  tilt10 = constrain(tilt10, TILT_MIN * 10, TILT_MAX * 10);
  while (panD != pan10 || tiltD != tilt10) {
    int dp = pan10 - panD, dt = tilt10 - tiltD;
    panD += constrain(dp, -10, 10);
    tiltD += constrain(dt, -10, 10);
    writeServoD(CH_PAN, panD);
    writeServoD(CH_TILT, tiltD);
    delay(STEP_MS);
  }
}

void moveTo(int pan, int tilt) {
  moveToD(pan * 10, tilt * 10);
}

// Time to swing back to rest before the trigger servo goes limp.
const int TRIGGER_RETURN_MS = 400;

// Trigger servo off: no pulse, so it goes limp and holds no pressure on the gun.
void releaseTrigger() {
  pwm.setPWM(CH_TRIGGER, 0, 4096);  // 4096 = PCA9685 "fully off"
}

// Pull back to rest, then go limp. The trigger servo is only powered during a shot.
void triggerToRest() {
  writeServo(CH_TRIGGER, triggerRest);
  delay(TRIGGER_RETURN_MS);
  releaseTrigger();
}

void fire() {
  writeServo(CH_TRIGGER, triggerFire);  // push through the trigger at full force
  delay(triggerHoldMs);
  triggerToRest();                      // back off and go limp: no pent-up pressure
}

// Whole degrees (rounded) for the old '?' command.
void reportPose() {
  Serial.print("OK ");
  Serial.print((panD + 5) / 10);
  Serial.print(",");
  Serial.println((tiltD + 5) / 10);
}

void handle(char *cmd) {
  char op = toupper(cmd[0]);
  char *args = cmd + 1;
  int a, b;

  switch (op) {
    case 'P':
      moveToD(atoi(args) * 10, tiltD);
      reportPose();
      break;
    case 'T':
      moveToD(panD, atoi(args) * 10);
      reportPose();
      break;
    case 'B':
      if (sscanf(args, "%d,%d", &a, &b) != 2) { Serial.println("ERR usage B<pan10>,<tilt10>"); return; }
      moveToD(a, b);
      Serial.print("OK ");
      Serial.print(panD);
      Serial.print(",");
      Serial.println(tiltD);
      break;
    case 'Q':
      Serial.print("OK ");
      Serial.print(panD);
      Serial.print(",");
      Serial.println(tiltD);
      break;
    case 'V':
      Serial.println("OK v2");
      break;
    case 'A':
      if (sscanf(args, "%d,%d", &a, &b) != 2) { Serial.println("ERR usage A<pan>,<tilt>"); return; }
      moveTo(a, b);
      reportPose();
      break;
    case 'S':
      if (sscanf(args, "%d,%d", &a, &b) != 2 || a < 0 || a > 15) { Serial.println("ERR usage S<ch>,<deg>"); return; }
      writeServo(a, b);
      if (a == CH_PAN) panD = constrain(b, 0, 180) * 10;
      if (a == CH_TILT) tiltD = constrain(b, 0, 180) * 10;
      Serial.println("OK");
      break;
    case 'F':
      fire();
      Serial.println("OK fired");
      break;
    case 'C': {
      int ms;
      if (sscanf(args, "%d,%d,%d", &a, &b, &ms) != 3) { Serial.println("ERR usage C<rest>,<fire>,<holdms>"); return; }
      triggerRest = constrain(a, DEG_HARD_MIN, DEG_HARD_MAX);
      triggerFire = constrain(b, DEG_HARD_MIN, DEG_HARD_MAX);
      triggerHoldMs = constrain(ms, 50, 8000);  // long holds let a weak servo keep pushing
      // Settings only - the trigger servo isn't moved (it stays limp until a shot).
      Serial.println("OK");
      break;
    }
    case 'Z':
      moveTo(SAFE_PAN, SAFE_TILT);
      reportPose();
      break;
    case 'H':
      moveTo(HOME_PAN, HOME_TILT);
      reportPose();
      break;
    case '?':
      reportPose();
      break;
    case 'R':
      // Stop the pulse so the servo goes limp and can be turned by hand.
      // 4096 = the PCA9685's "fully off" flag.
      if (args[0] == '\0') {
        for (uint8_t ch = 0; ch < 16; ch++) pwm.setPWM(ch, 0, 4096);
        Serial.println("OK released all");
      } else {
        a = atoi(args);
        if (a < 0 || a > 15) { Serial.println("ERR usage R<ch> (0-15)"); return; }
        pwm.setPWM(a, 0, 4096);
        Serial.println("OK released");
      }
      break;
    case 'I':
      // I2C check: does the PCA9685 answer at address 0x40?
      Wire.beginTransmission(0x40);
      Serial.println(Wire.endTransmission() == 0 ? "OK pca9685 found" : "OK pca9685 MISSING");
      break;
    default:
      Serial.println("ERR unknown command");
  }
}

void setup() {
  Serial.begin(115200);
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);  // standard analog servos run at 50 Hz
  delay(10);

  releaseTrigger();  // trigger stays limp until a shot
  writeServoD(CH_PAN, panD);
  writeServoD(CH_TILT, tiltD);
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) {
        line[lineLen] = '\0';
        handle(line);
        lineLen = 0;
      }
    } else if (lineLen < sizeof(line) - 1) {
      line[lineLen++] = c;
    }
  }
}
