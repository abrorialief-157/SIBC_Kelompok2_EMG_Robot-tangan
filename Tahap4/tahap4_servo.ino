// Tahap 4 - Servo tangan robot + streaming EMG + fallback ambang (UTS SIBC 2026)
//
// - Tetap mengirim EMG 1 kHz ke PC (satu angka per baris), sama seperti Tahap 1.
// - Menerima dari PC:  "S45" / "S70"  -> sudut servo (45 = terbuka, 70 = menggenggam)
//                      "T<on>,<off>"  -> ambang fallback (disimpan di EEPROM)
//   PC mengirim ulang sudut aktif tiap ~100 ms sebagai "detak jantung".
// - Fallback hanya aktif setelah perintah T pernah diterima (kalibrasi). Sebelum itu servo diam.
// - Jika tidak ada perintah dari PC > 500 ms, Arduino mengendalikan servo sendiri:
//   envelope lokal (DC dibuang -> notch 50 Hz -> |x| -> low-pass) dengan histeresis.
//
// Wiring: servo sinyal -> pin 9; servo VCC dari catu 5-6 V eksternal; GND servo, catu,
//         dan Arduino disatukan. Sensor EMG -> A0.

#include <Servo.h>
#include <EEPROM.h>

const int EMG_PIN = A0;
const int SERVO_PIN = 9;
const unsigned long TS_US = 1000;            // 1 kHz
// Sudut PERINTAH (sesuai tugas, dikirim Python): S45 = terbuka, S70 = menggenggam
const int ANGLE_OPEN = 45;
const int ANGLE_GRIP = 70;
// Sudut FISIK servo hasil kalibrasi (horn terpasang dengan offset +45 derajat)
const int SERVO_OPEN_DEG = 90;
const int SERVO_GRIP_DEG = 115;
const unsigned long PC_TIMEOUT_MS = 500;

// ---- ambang fallback (satuan ADC pada envelope lokal), bisa diubah lewat perintah T ----
float thrOn = 40.0, thrOff = 25.0;
const int EE_ADDR = 0;
const byte EE_MAGIC = 0xA5;      // penanda: ambang sudah dikalibrasi (disimpan di EEPROM)
bool calibrated = false;         // fallback HANYA aktif jika sudah dikalibrasi

// ---- envelope lokal: SAMA PERSIS dengan fungsi env_lokal() di tahap4_control.py ----
const float DC_ALPHA = 0.01;
const float ENV_ALPHA = 0.02;
// notch 50 Hz, Q = 10, fs = 1000 Hz (scipy.signal.iirnotch)
const float NB0 = 0.98453371, NB1 = -1.87269440, NB2 = 0.98453371;
const float NA1 = -1.87269440, NA2 = 0.96906742;

Servo servo;
unsigned long nextT;
unsigned long lastCmdMs = 0;
bool pcActive = false;
int angleNow = -1;
float dc = 512, env = 0;
float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
char buf[24];
byte n = 0;

void setAngle(int a) {
  if (a != angleNow) {
    angleNow = a;
    servo.write(a == ANGLE_GRIP ? SERVO_GRIP_DEG : SERVO_OPEN_DEG);
  }
}

void handleLine() {
  buf[n] = 0;
  if (buf[0] == 'S') {
    int a = atoi(buf + 1);
    if (a == ANGLE_OPEN || a == ANGLE_GRIP) {
      setAngle(a);
      lastCmdMs = millis();
      pcActive = true;
    }
  } else if (buf[0] == 'T') {
    char *c = strchr(buf, ',');
    if (c) {
      float on = atof(buf + 1), off = atof(c + 1);
      if (on > off && off > 0) {
        thrOn = on; thrOff = off;
        EEPROM.put(EE_ADDR, thrOn);
        EEPROM.put(EE_ADDR + 4, thrOff);
        EEPROM.update(EE_ADDR + 8, EE_MAGIC);
        calibrated = true;
      }
    }
  }
  n = 0;
}

void setup() {
  Serial.begin(115200);
  servo.attach(SERVO_PIN);
  setAngle(ANGLE_OPEN);
  float a, b;
  EEPROM.get(EE_ADDR, a);
  EEPROM.get(EE_ADDR + 4, b);
  if (EEPROM.read(EE_ADDR + 8) == EE_MAGIC && !isnan(a) && !isnan(b) && a > b && b > 0 && a < 2000) {
    thrOn = a; thrOff = b;
    calibrated = true;
  }
  nextT = micros();
}

void loop() {
  // --- baca perintah dari PC ---
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (n) handleLine();
    } else if (n < sizeof(buf) - 1) {
      buf[n++] = c;
    }
  }

  // --- sampling 1 kHz ---
  unsigned long now = micros();
  if ((long)(now - nextT) >= 0) {
    nextT += TS_US;
    int x = analogRead(EMG_PIN);
    Serial.println(x);

    // envelope lokal
    dc += ((float)x - dc) * DC_ALPHA;
    float xd = (float)x - dc;
    float yn = NB0 * xd + NB1 * x1 + NB2 * x2 - NA1 * y1 - NA2 * y2;
    x2 = x1; x1 = xd; y2 = y1; y1 = yn;
    env += (fabs(yn) - env) * ENV_ALPHA;

    // --- fallback bila PC tidak terdengar ---
    if (millis() - lastCmdMs > PC_TIMEOUT_MS) pcActive = false;
    if (!pcActive && calibrated) {
      if (env > thrOn) setAngle(ANGLE_GRIP);
      else if (env < thrOff) setAngle(ANGLE_OPEN);
    }
  }
}
