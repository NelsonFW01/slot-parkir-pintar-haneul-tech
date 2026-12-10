/*
 * ESP32-CAM (AI Thinker) - server foto sederhana untuk Slot Parkir Pintar
 * ---------------------------------------------------------
 * ESP32-CAM tidak memprediksi apa pun. Tugasnya hanya mengambil foto dan menyajikannya lewat WiFi:
 *     http://<IP_KAMERA>/capture   -> 1 foto JPEG (QVGA 320x240)
 *     http://<IP_KAMERA>/          -> teks "OK" (untuk cek koneksi)
 * Komputer (bridge.py) mengambil foto itu 2 kali per detik dan mengubahnya jadi fitur untuk model ML.
 *
 * Arduino IDE:
 *   Board  : "AI Thinker ESP32-CAM"  (jika tidak ada: "ESP32 Wrover Module")
 *   Upload : sambungkan IO0 ke GND saat upload, lepas setelah selesai lalu tekan tombol RESET.
 * WiFi    : isi SSID dan password di bawah. Pakai WiFi 2.4 GHz (ESP32 tidak mendukung 5 GHz).
 *           Komputer harus tersambung ke WiFi yang sama.
 * Catatan : jangan membagikan file ini ke publik setelah password diisi.
 * Jika muncul error "no member named pin_sccb_sda", ganti dengan pin_sscb_sda (versi library lama).
 */
#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>

const char* WIFI_SSID = "ISI_NAMA_WIFI";
const char* WIFI_PASS = "ISI_PASSWORD_WIFI";


// Pin kamera AI Thinker
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

WebServer server(80);
bool camOk = false;
esp_err_t camErr = ESP_FAIL;

void handleRoot() {
  String msg;
  if (camOk) msg = "OK. Kamera siap. Ambil foto di /capture";
  else msg = "SERVER JALAN, TAPI KAMERA GAGAL. Kode error: 0x" + String((unsigned)camErr, HEX) +
             ". Cek kabel flat kamera (tekan sampai klik) dan daya USB.";
  server.send(200, "text/plain", msg);
}

void handleCapture() {
  if (!camOk) {
    server.send(503, "text/plain", "kamera belum siap, kode error 0x" + String((unsigned)camErr, HEX));
    return;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    server.send(500, "text/plain", "capture gagal");
    return;
  }
  server.sendHeader("Cache-Control", "no-store");
  server.setContentLength(fb->len);
  server.send(200, "image/jpeg", "");
  WiFiClient client = server.client();
  client.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

// mode 1 = pengaturan utama, 2 = lebih ringan, 3 = paling aman (buffer di DRAM)
bool initCamera(int mode) {   // kode error disimpan di camErr
  camera_config_t config = {};   // semua isi dinolkan dulu
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = (mode == 1) ? 20000000 : 10000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;   // 320x240, cukup untuk fitur 64x48 dan cepat
  config.jpeg_quality = 12;
  bool ps = psramFound();
  config.fb_count = (mode == 1 && ps) ? 2 : 1;
  config.grab_mode = (mode == 1) ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
  config.fb_location = (ps && mode != 3) ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;

  camErr = esp_camera_init(&config);
  return camErr == ESP_OK;
}

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);          // matikan power-save WiFi supaya respons tidak lambat/timeout
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("WiFi menyambung");
  unsigned long t = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t < 20000) {
    delay(400);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println();
    Serial.print("Tersambung. Alamat kamera: http://");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println(" GAGAL (cek SSID/password, harus WiFi 2.4 GHz)");
  }
}

void setup() {
  Serial.begin(115200);
  Serial.println();
  Serial.print("PSRAM: ");
  Serial.println(psramFound() ? "ada" : "TIDAK ADA (Tools > PSRAM harus Enabled)");
  // Coba sampai 3 kali. Server web tetap dijalankan walau kamera gagal,
  // supaya alamat http://IP_KAMERA/ menampilkan kode errornya.
  for (int i = 1; i <= 3 && !camOk; i++) {
    camOk = initCamera(i);
    if (!camOk) {
      Serial.print("Kamera gagal diinisialisasi (mode ");
      Serial.print(i);
      Serial.print(" dari 3), kode error: 0x");
      Serial.println((unsigned)camErr, HEX);
      esp_camera_deinit();
      delay(500);
    }
  }
  if (camOk) Serial.println("Kamera OK.");
  else Serial.println("KAMERA GAGAL di ketiga mode. Cek kabel flat kamera, daya, dan Tools > Core Debug Level = Error untuk melihat sebabnya.");
  connectWiFi();
  server.on("/", handleRoot);
  server.on("/capture", handleCapture);
  server.begin();
  Serial.println("Server foto siap.");
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }
  server.handleClient();
}