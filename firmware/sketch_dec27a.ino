/*
 * BrachioGraph Robot Arm Controller
 * Serial-controlled firmware with calibration support
 *
 * Protocol: ASCII text, newline-terminated
 * Response: OK [data] or ERR [message]
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <EEPROM.h>
#include <math.h>

// ============== Hardware Configuration ==============
Adafruit_PWMServoDriver pca = Adafruit_PWMServoDriver(0x40);
const uint16_t SERVO_FREQ = 50;

const uint8_t CH_BASE  = 0;
const uint8_t CH_ELBOW = 1;
const uint8_t CH_LIFT  = 2;

// Servo limits (safety bounds)
const int SERVO_MIN_US = 400;
const int SERVO_MAX_US = 2600;

// ============== State Machine ==============
enum State { STATE_IDLE, STATE_CALIBRATE, STATE_EXECUTE };
State currentState = STATE_IDLE;

// ============== Calibration Data ==============
struct Calibration {
  uint32_t magic;        // Magic number to verify valid data
  int base_center;
  int elbow_center;
  int lift_up;
  int lift_down;
  int park_base;
  int park_elbow;
};

const uint32_t EEPROM_MAGIC = 0xBEAC0101;
const int EEPROM_ADDR = 0;

// Default calibration values
Calibration cal = {
  EEPROM_MAGIC,
  1550,   // base_center
  1600,   // elbow_center
  1800,   // lift_up
  2450,   // lift_down
  1200,   // park_base
  1200    // park_elbow
};

// ============== Current State ==============
int current_base_us = 1550;
int current_elbow_us = 1600;
int current_lift_us = 1800;
bool pen_is_down = false;

// ============== Serial Buffer ==============
const int CMD_BUFFER_SIZE = 64;
char cmdBuffer[CMD_BUFFER_SIZE];
int cmdIndex = 0;

// ============== Firmware Version ==============
const char* VERSION = "1.0";

// ============== Utility Functions ==============

// Cosine easing for smooth motion
float ease(float t) {
  return 0.5 * (1 - cos(t * PI));
}

// Convert microseconds to PCA9685 ticks
uint16_t usToTicks(int us) {
  long ticks = (long)us * 4096L / 20000L;
  return constrain(ticks, 0, 4095);
}

// Constrain servo value to safe range
int constrainServo(int us) {
  return constrain(us, SERVO_MIN_US, SERVO_MAX_US);
}

// Set servo directly
void setServo(uint8_t channel, int us) {
  us = constrainServo(us);
  pca.setPWM(channel, 0, usToTicks(us));

  // Track current positions
  if (channel == CH_BASE) current_base_us = us;
  else if (channel == CH_ELBOW) current_elbow_us = us;
  else if (channel == CH_LIFT) current_lift_us = us;
}

// Set base and elbow together
void setBaseElbow(int base_us, int elbow_us) {
  setServo(CH_BASE, base_us);
  setServo(CH_ELBOW, elbow_us);
}

// Interpolated move with cosine easing
void interpolatedMove(int target_base, int target_elbow, int duration_ms) {
  int start_base = current_base_us;
  int start_elbow = current_elbow_us;

  const int step_ms = 10;  // Update every 10ms
  int steps = duration_ms / step_ms;
  if (steps < 1) steps = 1;

  for (int i = 0; i <= steps; i++) {
    float t = (float)i / steps;
    float eased = ease(t);

    int base_us = start_base + (target_base - start_base) * eased;
    int elbow_us = start_elbow + (target_elbow - start_elbow) * eased;

    setBaseElbow(base_us, elbow_us);
    delay(step_ms);
  }
}

// ============== EEPROM Functions ==============

void loadCalibration() {
  Calibration loaded;
  EEPROM.get(EEPROM_ADDR, loaded);

  if (loaded.magic == EEPROM_MAGIC) {
    cal = loaded;
  }
  // Otherwise keep defaults
}

void saveCalibration() {
  cal.magic = EEPROM_MAGIC;
  EEPROM.put(EEPROM_ADDR, cal);
  EEPROM.commit();
}

// ============== Command Processing ==============

void sendOK(const char* msg = nullptr) {
  if (msg) {
    Serial.print("OK ");
    Serial.println(msg);
  } else {
    Serial.println("OK");
  }
}

void sendOKf(const char* format, ...) {
  char buffer[64];
  va_list args;
  va_start(args, format);
  vsnprintf(buffer, sizeof(buffer), format, args);
  va_end(args);
  Serial.print("OK ");
  Serial.println(buffer);
}

void sendERR(const char* msg) {
  Serial.print("ERR ");
  Serial.println(msg);
}

const char* stateToString(State s) {
  switch (s) {
    case STATE_IDLE: return "IDLE";
    case STATE_CALIBRATE: return "CALIBRATE";
    case STATE_EXECUTE: return "EXECUTE";
    default: return "UNKNOWN";
  }
}

void processCommand(char* cmd) {
  // Trim leading/trailing whitespace
  while (*cmd == ' ') cmd++;
  char* end = cmd + strlen(cmd) - 1;
  while (end > cmd && (*end == ' ' || *end == '\r' || *end == '\n')) {
    *end = '\0';
    end--;
  }

  if (strlen(cmd) == 0) return;

  // Parse command and arguments
  char* token = strtok(cmd, " ");
  if (!token) return;

  // PING - connectivity check
  if (strcmp(token, "PING") == 0) {
    sendOK("PONG");
    return;
  }

  // INFO - firmware info
  if (strcmp(token, "INFO") == 0) {
    sendOKf("VERSION=%s STATE=%s", VERSION, stateToString(currentState));
    return;
  }

  // MODE - set operating mode
  if (strcmp(token, "MODE") == 0) {
    token = strtok(NULL, " ");
    if (!token) {
      sendERR("MODE requires argument");
      return;
    }

    if (strcmp(token, "CALIBRATE") == 0) {
      currentState = STATE_CALIBRATE;
      sendOK("MODE=CALIBRATE");
    } else if (strcmp(token, "EXECUTE") == 0) {
      currentState = STATE_EXECUTE;
      sendOK("MODE=EXECUTE");
    } else if (strcmp(token, "IDLE") == 0) {
      currentState = STATE_IDLE;
      sendOK("MODE=IDLE");
    } else {
      sendERR("Unknown mode");
    }
    return;
  }

  // SERVO - direct servo control
  if (strcmp(token, "SERVO") == 0) {
    char* ch_str = strtok(NULL, " ");
    char* us_str = strtok(NULL, " ");

    if (!ch_str || !us_str) {
      sendERR("SERVO requires channel and microseconds");
      return;
    }

    int ch = atoi(ch_str);
    int us = atoi(us_str);

    if (ch < 0 || ch > 2) {
      sendERR("Invalid channel (0-2)");
      return;
    }

    if (us < SERVO_MIN_US || us > SERVO_MAX_US) {
      sendERR("Value out of range (500-2500)");
      return;
    }

    setServo(ch, us);
    sendOKf("SERVO ch=%d us=%d", ch, us);
    return;
  }

  // POS - query current positions
  if (strcmp(token, "POS") == 0) {
    sendOKf("B=%d E=%d L=%d", current_base_us, current_elbow_us, current_lift_us);
    return;
  }

  // MOVE - interpolated move
  if (strcmp(token, "MOVE") == 0) {
    char* base_str = strtok(NULL, " ");
    char* elbow_str = strtok(NULL, " ");
    char* dur_str = strtok(NULL, " ");

    if (!base_str || !elbow_str || !dur_str) {
      sendERR("MOVE requires base_us elbow_us duration_ms");
      return;
    }

    int base_us = atoi(base_str);
    int elbow_us = atoi(elbow_str);
    int duration_ms = atoi(dur_str);

    if (base_us < SERVO_MIN_US || base_us > SERVO_MAX_US ||
        elbow_us < SERVO_MIN_US || elbow_us > SERVO_MAX_US) {
      sendERR("Servo values out of range");
      return;
    }

    if (duration_ms < 10) duration_ms = 10;
    if (duration_ms > 5000) duration_ms = 5000;

    interpolatedMove(base_us, elbow_us, duration_ms);
    sendOK("MOVE");
    return;
  }

  // LIFT - pen up/down
  if (strcmp(token, "LIFT") == 0) {
    token = strtok(NULL, " ");
    if (!token) {
      sendERR("LIFT requires UP or DOWN");
      return;
    }

    if (strcmp(token, "UP") == 0) {
      setServo(CH_LIFT, cal.lift_up);
      pen_is_down = false;
      sendOK("LIFT=UP");
    } else if (strcmp(token, "DOWN") == 0) {
      setServo(CH_LIFT, cal.lift_down);
      pen_is_down = true;
      sendOK("LIFT=DOWN");
    } else {
      sendERR("LIFT requires UP or DOWN");
    }
    return;
  }

  // CENTER - move channel to calibrated center
  if (strcmp(token, "CENTER") == 0) {
    token = strtok(NULL, " ");
    if (!token) {
      // Move all to center
      setServo(CH_BASE, cal.base_center);
      setServo(CH_ELBOW, cal.elbow_center);
      sendOK("CENTER all");
      return;
    }

    int ch = atoi(token);
    if (ch == 0) {
      setServo(CH_BASE, cal.base_center);
      sendOKf("CENTER ch=%d us=%d", ch, cal.base_center);
    } else if (ch == 1) {
      setServo(CH_ELBOW, cal.elbow_center);
      sendOKf("CENTER ch=%d us=%d", ch, cal.elbow_center);
    } else {
      sendERR("Invalid channel for CENTER");
    }
    return;
  }

  // PARK - move to park position
  if (strcmp(token, "PARK") == 0) {
    // Lift pen first
    setServo(CH_LIFT, cal.lift_up);
    pen_is_down = false;
    delay(200);

    // Move to park
    interpolatedMove(cal.park_base, cal.park_elbow, 500);
    sendOK("PARK");
    return;
  }

  // HOME - move to calibrated center
  if (strcmp(token, "HOME") == 0) {
    // Lift pen first
    setServo(CH_LIFT, cal.lift_up);
    pen_is_down = false;
    delay(200);

    // Move to center
    interpolatedMove(cal.base_center, cal.elbow_center, 500);
    sendOK("HOME");
    return;
  }

  // CAL - set calibration parameter
  if (strcmp(token, "CAL") == 0) {
    char* param = strtok(NULL, " ");
    char* val_str = strtok(NULL, " ");

    if (!param || !val_str) {
      sendERR("CAL requires parameter and value");
      return;
    }

    int value = atoi(val_str);

    if (strcmp(param, "BASE_CENTER") == 0) {
      cal.base_center = constrainServo(value);
      sendOKf("CAL BASE_CENTER=%d", cal.base_center);
    } else if (strcmp(param, "ELBOW_CENTER") == 0) {
      cal.elbow_center = constrainServo(value);
      sendOKf("CAL ELBOW_CENTER=%d", cal.elbow_center);
    } else if (strcmp(param, "LIFT_UP") == 0) {
      cal.lift_up = constrainServo(value);
      sendOKf("CAL LIFT_UP=%d", cal.lift_up);
    } else if (strcmp(param, "LIFT_DOWN") == 0) {
      cal.lift_down = constrainServo(value);
      sendOKf("CAL LIFT_DOWN=%d", cal.lift_down);
    } else if (strcmp(param, "PARK_BASE") == 0) {
      cal.park_base = constrainServo(value);
      sendOKf("CAL PARK_BASE=%d", cal.park_base);
    } else if (strcmp(param, "PARK_ELBOW") == 0) {
      cal.park_elbow = constrainServo(value);
      sendOKf("CAL PARK_ELBOW=%d", cal.park_elbow);
    } else {
      sendERR("Unknown calibration parameter");
    }
    return;
  }

  // GETCAL - query calibration values
  if (strcmp(token, "GETCAL") == 0) {
    sendOKf("BC=%d EC=%d LU=%d LD=%d PB=%d PE=%d",
            cal.base_center, cal.elbow_center,
            cal.lift_up, cal.lift_down,
            cal.park_base, cal.park_elbow);
    return;
  }

  // SAVE - save calibration to EEPROM
  if (strcmp(token, "SAVE") == 0) {
    saveCalibration();
    sendOK("SAVE");
    return;
  }

  // LOAD - load calibration from EEPROM
  if (strcmp(token, "LOAD") == 0) {
    loadCalibration();
    sendOK("LOAD");
    return;
  }

  // STOP - emergency stop
  if (strcmp(token, "STOP") == 0) {
    // Lift pen immediately
    setServo(CH_LIFT, cal.lift_up);
    pen_is_down = false;

    currentState = STATE_IDLE;
    sendOK("STOP");
    return;
  }

  // Unknown command
  sendERR("Unknown command");
}

// ============== Setup ==============

void setup() {
  // Initialize serial
  Serial.begin(115200);

  // Initialize I2C and PCA9685
  Wire.begin();
  pca.begin();
  pca.setPWMFreq(SERVO_FREQ);

  // Initialize EEPROM
  EEPROM.begin(sizeof(Calibration) + 4);

  // Load calibration from EEPROM
  loadCalibration();

  // Start with pen up
  setServo(CH_LIFT, cal.lift_up);
  delay(500);

  // Smoothly move to park position (not instant jump)
  // Start from center and interpolate to park
  current_base_us = cal.base_center;
  current_elbow_us = cal.elbow_center;
  setServo(CH_BASE, current_base_us);
  setServo(CH_ELBOW, current_elbow_us);
  delay(300);

  // Interpolated move to park
  interpolatedMove(cal.park_base, cal.park_elbow, 1000);

  delay(200);

  // Ready
  currentState = STATE_IDLE;
  Serial.println("OK READY");
}

// ============== Main Loop ==============

void loop() {
  // Read serial commands
  while (Serial.available()) {
    char c = Serial.read();

    if (c == '\n' || c == '\r') {
      if (cmdIndex > 0) {
        cmdBuffer[cmdIndex] = '\0';
        processCommand(cmdBuffer);
        cmdIndex = 0;
      }
    } else if (cmdIndex < CMD_BUFFER_SIZE - 1) {
      cmdBuffer[cmdIndex++] = c;
    }
  }
}
