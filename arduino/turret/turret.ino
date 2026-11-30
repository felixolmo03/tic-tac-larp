// Tic-Tac-Toe turret firmware: Arduino Nano + PCA9685.
// Listens on USB serial (115200 baud) for one command per line and replies
// "OK ..." or "ERR ...". All game/vision logic lives on the laptop.
//
// Commands:
//   P<deg>          move pan servo to angle (smoothly)
//   T<deg>          move tilt servo to angle (smoothly)
//   A<pan>,<tilt>   move pan and tilt together
//   S<ch>,<deg>     set any PCA9685 channel directly (for testing)
//   F               fire: pull trigger, hold, release
//   C<r>,<f>,<ms>   set trigger rest angle, fire angle, hold time
//   H               go to home pose
//   Z               go to SAFE pose (pointing at the floor in front of the board)
//   ?               report current pan/tilt
//   I               check the PCA9685 answers on I2C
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
const int SAFE_TILT = 40;

// ---- Trigger defaults. Tune live with "C<rest>,<fire>,<holdms>" (trigger_tune.py), then copy the winners here. ----
int triggerRest = 90;
int triggerFire = 30;
int triggerHoldMs = 300;

// Delay per 1-degree step when moving; higher = slower and less jerky.
const int STEP_MS = 8;

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);
int panDeg = SAFE_PAN;   // boot straight into the safe pose
int tiltDeg = SAFE_TILT;
char line[32];
uint8_t lineLen = 0;

void writeServo(uint8_t ch, int deg) {
  long ticks = map(deg, 0, 180, SERVOMIN, SERVOMAX);
  pwm.setPWM(ch, 0, constrain(ticks, TICKS_HARD_MIN, TICKS_HARD_MAX));
}

// Move pan and tilt together, one degree at a time, so the gun doesn't jerk.
void moveTo(int pan, int tilt) {
  pan = constrain(pan, PAN_MIN, PAN_MAX);
  tilt = constrain(tilt, TILT_MIN, TILT_MAX);
  while (panDeg != pan || tiltDeg != tilt) {
    if (panDeg != pan) panDeg += (pan > panDeg) ? 1 : -1;
    if (tiltDeg != tilt) tiltDeg += (tilt > tiltDeg) ? 1 : -1;
    writeServo(CH_PAN, panDeg);
    writeServo(CH_TILT, tiltDeg);
    delay(STEP_MS);
  }
}

void fire() {
  writeServo(CH_TRIGGER, triggerFire);
  delay(triggerHoldMs);
  writeServo(CH_TRIGGER, triggerRest);
  delay(200);
}

void reportPose() {
  Serial.print("OK ");
  Serial.print(panDeg);
  Serial.print(",");
  Serial.println(tiltDeg);
}

void handle(char *cmd) {
  char op = toupper(cmd[0]);
  char *args = cmd + 1;
  int a, b;

  switch (op) {
    case 'P':
      moveTo(atoi(args), tiltDeg);
      reportPose();
      break;
    case 'T':
      moveTo(panDeg, atoi(args));
      reportPose();
      break;
    case 'A':
      if (sscanf(args, "%d,%d", &a, &b) != 2) { Serial.println("ERR usage A<pan>,<tilt>"); return; }
      moveTo(a, b);
      reportPose();
      break;
    case 'S':
      if (sscanf(args, "%d,%d", &a, &b) != 2 || a < 0 || a > 15) { Serial.println("ERR usage S<ch>,<deg>"); return; }
      writeServo(a, b);
      if (a == CH_PAN) panDeg = constrain(b, 0, 180);
      if (a == CH_TILT) tiltDeg = constrain(b, 0, 180);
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
      writeServo(CH_TRIGGER, triggerRest);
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

  writeServo(CH_TRIGGER, triggerRest);
  writeServo(CH_PAN, panDeg);
  writeServo(CH_TILT, tiltDeg);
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
