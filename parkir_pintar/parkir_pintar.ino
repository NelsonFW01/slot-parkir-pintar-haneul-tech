/*
 * Slot Parkir Pintar (Smart Parking) - ESP32 firmware, versi 1 sensor (IR obstacle saja)
 * ---------------------------------------------------------
 * Sensor  : IR obstacle (ada benda/kendaraan di slot) -> GPIO26
 * Output  : OLED I2C (SDA 21, SCL 22)
 *           Relay 2CH tanpa beban (IN1 = 32 penanda terisi, IN2 = 33 lampu peringatan)
 *           LED indikator opsional (hijau 25, kuning 14, merah 13)
 *
 * Alur:
 *   ESP32 membaca sensor IR tiap 50 ms, lalu merangkum 5 detik terakhir (100 sampel) jadi 4 fitur:
 *     ir_ratio         = porsi waktu IR mendeteksi benda (0..1)
 *     ir_changes       = berapa kali status IR berubah (ada <-> tidak ada)
 *     ir_longest       = deretan "ada benda" terpanjang, dibagi panjang jendela (0..1)
 *     ir_since_change  = lama sejak perubahan terakhir, dibagi panjang jendela (0..1)
 *   ESP32 kirim "DATA,ir_ratio,ir_changes,ir_longest,ir_since_change\n" tiap 1 detik lewat Serial
 *   PC (bridge.py) memprediksi pakai model ML lalu membalas "LABEL:<0|1|2>\n"
 *   ESP32 menyalakan output SESUAI LABEL dari model (bukan if-else dari sensor)
 *
 * Edge AI: ESP32 juga menjalankan model sendiri (edge_model.h, DecisionTree hasil train_model.py) dari 4 fitur IR.
 *   - Jika label dari PC masuk (model gabungan IR + kamera), output mengikuti PC.
 *   - Jika PC/kamera/bridge mati lebih dari 5 detik, output otomatis mengikuti model edge di ESP32.
 *   ESP32 juga mengirim "EDGE,<label>" tiap detik supaya dashboard bisa membandingkan.
 *
 *   0 = Kosong    -> LED hijau, semua relay mati
 *   1 = Manuver   -> LED kuning, relay 2 (lampu peringatan) nyala
 *   2 = Terisi    -> LED merah, relay 1 (penanda terisi / palang simulasi) nyala
 *
 * Library yang perlu diinstal (Arduino IDE > Library Manager):
 *   - Adafruit SSD1306
 *   - Adafruit GFX Library
 * Board: "ESP32 Dev Module" (paket "esp32" by Espressif)
 *
 * Catatan: letakkan file ini di folder bernama "parkir_pintar".
 */

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "edge_model.h"   // dibuat otomatis oleh train_model.py

// ---------------- Pin ----------------
const int PIN_IR = 26;
const int PIN_SDA = 21;
const int PIN_SCL = 22;
const int PIN_RELAY_BAR = 32;     // IN1 (penanda terisi)
const int PIN_RELAY_LAMP = 33;    // IN2 (lampu peringatan)
const int PIN_LED_GREEN = 25;     // opsional
const int PIN_LED_YELLOW = 14;    // opsional
const int PIN_LED_RED = 13;       // opsional

// ---------------- Konfigurasi ----------------
const bool RELAY_ACTIVE_LOW = true;           // banyak modul relay aktif LOW. Ubah ke false jika terbalik.
const bool IR_ACTIVE_LOW = true;              // modul IR obstacle umumnya OUT = LOW saat ada benda
const int WINDOW = 100;                       // 100 sampel x 50 ms = jendela 5 detik
const unsigned long SAMPLE_MS = 50;
const unsigned long SEND_MS = 1000;
const unsigned long LABEL_TIMEOUT_MS = 5000;  // jika tidak ada label > 5 dtk, output dimatikan
const int OLED_ADDR = 0x3C;                   // jika layar kosong, coba 0x3D

const char* LABEL_NAMES[] = {"KOSONG", "MANUVER", "TERISI"};

// ---------------- State ----------------
Adafruit_SSD1306 display(128, 64, &Wire, -1);
bool oledOk = false;

uint8_t irBuf[WINDOW];
int head = 0;    // posisi tulis berikutnya (juga data paling lama saat buffer penuh)
int count = 0;   // jumlah sampel valid di buffer

int currentLabel = -1;      // label dari PC
int edgeLabel = -1;         // label dari model di ESP32 (edge)
unsigned long lastLabelMs = 0;
unsigned long lastSampleMs = 0;
unsigned long lastSendMs = 0;

float lastIrRatio = 0, lastLongest = 0;
int lastIrChanges = 0;
String rxBuffer = "";

void setRelay(int pin, bool on) {
  if (RELAY_ACTIVE_LOW) digitalWrite(pin, on ? LOW : HIGH);
  else digitalWrite(pin, on ? HIGH : LOW);
}

bool labelValid() {
  return currentLabel >= 0 && (millis() - lastLabelMs) <= LABEL_TIMEOUT_MS;
}

void allOff() {
  digitalWrite(PIN_LED_GREEN, LOW);
  digitalWrite(PIN_LED_YELLOW, LOW);
  digitalWrite(PIN_LED_RED, LOW);
  setRelay(PIN_RELAY_BAR, false);
  setRelay(PIN_RELAY_LAMP, false);
}

// Label yang dipakai untuk output: dari PC jika masih segar, jika tidak dari model edge, jika tidak ada = -1
int activeLabel() {
  if (labelValid()) return currentLabel;
  if (EDGE_MODEL_READY && count >= WINDOW && edgeLabel >= 0) return edgeLabel;
  return -1;
}

void applyOutputs() {
  int lab = activeLabel();
  if (lab < 0) {
    allOff();
    return;
  }
  digitalWrite(PIN_LED_GREEN, lab == 0 ? HIGH : LOW);
  digitalWrite(PIN_LED_YELLOW, lab == 1 ? HIGH : LOW);
  digitalWrite(PIN_LED_RED, lab == 2 ? HIGH : LOW);
  setRelay(PIN_RELAY_BAR, lab == 2);
  setRelay(PIN_RELAY_LAMP, lab == 1);
}

void showOled() {
  if (!oledOk) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print("Slot Parkir Pintar");

  if (count < WINDOW) {
    display.setCursor(0, 24);
    display.println("Mengumpulkan data...");
    display.setCursor(0, 40);
    display.print(count);
    display.print(" / ");
    display.print(WINDOW);
  } else if (activeLabel() < 0) {
    display.setCursor(0, 20);
    display.println("Menunggu prediksi");
    display.println("dari PC (bridge.py)");
  } else {
    display.setTextSize(2);
    display.setCursor(0, 14);
    display.print(LABEL_NAMES[activeLabel()]);
    display.setTextSize(1);
    display.setCursor(100, 50);
    display.print(labelValid() ? "PC" : "EDGE");
    display.setTextSize(1);
    display.setCursor(0, 38);
    display.print("IR:");
    display.print(lastIrRatio, 2);
    display.print("  ganti:");
    display.print(lastIrChanges);
    display.setCursor(0, 50);
    display.print("Terlama:");
    display.print(lastLongest, 2);
  }
  display.display();
}

// Ambil 1 sampel IR dan simpan di buffer melingkar
void sampleSensors() {
  bool irHigh = digitalRead(PIN_IR);
  irBuf[head] = (irHigh == !IR_ACTIVE_LOW) ? 1 : 0;   // 1 = ada benda
  head = (head + 1) % WINDOW;
  if (count < WINDOW) count++;
}

// Hitung 4 fitur dari 5 detik terakhir. Return false jika buffer belum penuh.
bool computeFeatures(float &irRatio, int &irChanges, float &longest, float &sinceChange) {
  if (count < WINDOW) return false;

  int irSum = 0, changes = 0;
  int run = 0, longestRun = 0;
  int lastChangeIdx = 0;   // indeks (0 = paling lama) saat status terakhir berubah
  uint8_t prev = 0;

  for (int i = 0; i < WINDOW; i++) {
    int idx = (head + i) % WINDOW;  // urut dari data paling lama ke paling baru
    uint8_t ir = irBuf[idx];
    irSum += ir;
    if (i > 0 && ir != prev) {
      changes++;
      lastChangeIdx = i;
    }
    if (ir) {
      run++;
      if (run > longestRun) longestRun = run;
    } else {
      run = 0;
    }
    prev = ir;
  }

  irRatio = (float)irSum / WINDOW;
  irChanges = changes;
  longest = (float)longestRun / WINDOW;
  sinceChange = (float)(WINDOW - 1 - lastChangeIdx) / WINDOW;
  return true;
}

void handleSerial() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      rxBuffer.trim();
      if (rxBuffer.startsWith("LABEL:")) {
        int v = rxBuffer.substring(6).toInt();
        if (v >= 0 && v <= 2) {
          currentLabel = v;
          lastLabelMs = millis();
        }
      }
      rxBuffer = "";
    } else if (c != '\r') {
      rxBuffer += c;
      if (rxBuffer.length() > 32) rxBuffer = "";  // proteksi buffer
    }
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(PIN_IR, INPUT);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_RELAY_BAR, OUTPUT);
  pinMode(PIN_RELAY_LAMP, OUTPUT);
  allOff();

  Wire.begin(PIN_SDA, PIN_SCL);
  oledOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (!oledOk) {
    Serial.println("# OLED tidak terdeteksi (sistem tetap jalan tanpa layar)");
  }

  // Tes singkat saat boot: semua LED kedip sekali
  digitalWrite(PIN_LED_GREEN, HIGH);
  digitalWrite(PIN_LED_YELLOW, HIGH);
  digitalWrite(PIN_LED_RED, HIGH);
  delay(400);
  allOff();

  Serial.println("# Parkir Pintar siap. Mengisi jendela data 5 detik...");
  showOled();
}

void loop() {
  handleSerial();
  unsigned long now = millis();

  if (now - lastSampleMs >= SAMPLE_MS) {
    lastSampleMs = now;
    sampleSensors();
  }

  if (now - lastSendMs >= SEND_MS) {
    lastSendMs = now;
    float irRatio, longest, sinceChange;
    int irChanges;
    if (computeFeatures(irRatio, irChanges, longest, sinceChange)) {
      lastIrRatio = irRatio;
      lastIrChanges = irChanges;
      lastLongest = longest;
      if (EDGE_MODEL_READY) {
        float x[4] = {irRatio, (float)irChanges, longest, sinceChange};   // urutan sama dengan train_model.py
        edgeLabel = edge_predict(x);
        Serial.print("EDGE,");
        Serial.println(edgeLabel);
      }
      Serial.print("DATA,");
      Serial.print(irRatio, 3);
      Serial.print(",");
      Serial.print(irChanges);
      Serial.print(",");
      Serial.print(longest, 3);
      Serial.print(",");
      Serial.println(sinceChange, 3);
    }
    showOled();
  }

  applyOutputs();
}
