// Tahap 1 - Streaming EMG ke PC, 1000 sampel/s (target UTS >= 490 S/s)
// Sensor EMG -> A0. Satu angka ADC (0-1023) per baris.

const int EMG_PIN = A0;
const unsigned long TS_US = 1000;  // 1000 us = 1 kHz
unsigned long nextT;

void setup() {
  Serial.begin(115200);
  nextT = micros();
}

void loop() {
  unsigned long now = micros();
  if ((long)(now - nextT) >= 0) {
    nextT += TS_US;
    Serial.println(analogRead(EMG_PIN));
  }
}
