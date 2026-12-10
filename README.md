# Slot Parkir Pintar (ESP32 + IR obstacle + ESP32-CAM + Machine Learning)

**Tim Haneul Tech, Universitas Bina Nusantara (BINUS)**: Nelson Ferdinand Wangsaputra (ketua), Albertus Januario, Reynard Adrian, Gilmore.

Video demo: https://drive.google.com/file/d/1kzWN2YSjjqs_wpn479VDlZab3lrGTEu9/view?usp=drivesdk](https://drive.google.com/drive/folders/1CEJz2StHDF9kd9cT3pUr5CjN02oBwydf

Mendeteksi status 1 slot parkir miniatur: **Kosong / Manuver / Terisi**.
Dua sumber data digabung:
- **IR obstacle** (ESP32 DevKit): ada benda di slot atau tidak, dan pola hidup-matinya.
- **ESP32-CAM**: foto slot dari atas. Komputer membandingkan foto dengan foto slot kosong (ada kendaraan?) dan antar foto (ada gerakan?).

LDR dan PIR tidak dipakai.

## 1. Alur sistem
```
IR ──► ESP32 DevKit ──Serial "DATA,4 fitur IR"──► bridge.py ──► model.predict() ──► "LABEL:n" ──► ESP32 DevKit ──► OLED / relay / LED
                                                     ▲                                  │
ESP32-CAM ──WiFi, foto /capture 2x per detik─────────┘ (3 fitur kamera)                 └──► data/live_log.csv ──► dashboard Streamlit
```
ESP32-CAM hanya mengambil foto dan menyajikannya lewat WiFi. Inferensi model berjalan di komputer (Python), sesuai tabel PDF ("AI Inference: Python / Edge"). Jika tidak ada label masuk selama 5 detik (bridge mati, kamera putus), ESP32 DevKit beralih ke **model edge** yang berjalan di dirinya sendiri (lihat bagian Edge AI). Jika model edge belum dibuat, semua output dimatikan.

### Dua arsitektur model (dibandingkan otomatis)
`train_model.py` melatih dan membandingkan tiga model dengan cross-validation:
- **Gabungan-RandomForest**: 1 model membaca 7 fitur (IR + kamera) sekaligus.
- **Gabungan-DecisionTree**: pembanding sederhana.
- **Berlapis-RandomForest (kamera lalu IR)**: tahap 1 memakai kamera untuk menjawab "ada objek di slot?", tahap 2 memakai IR + kamera untuk memutuskan Kosong, Manuver, atau Terisi. Jadi IR bisa membatalkan alarm palsu kamera.

Pada data maket kami, model **Gabungan-RandomForest** terpilih (CV F1 macro 1,000; rincian di `model/metrics.json`). Paksa arsitektur lain dengan `python train_model.py --arch cascade` atau `--arch fused`.

### Edge AI (gratis, tanpa Edge Impulse)
Setelah training, `train_model.py` melatih satu **DecisionTree kecil** dari 4 fitur IR (yang sudah dihitung ESP32 sendiri) dan mengubahnya menjadi kode C: `parkir_pintar/edge_model.h`. Kode itu di-upload bersama sketch, sehingga ESP32 memprediksi sendiri **tanpa PC dan tanpa internet**. Isinya hasil training dari data Anda, bukan aturan tulisan tangan. Tidak ada library atau layanan berbayar.
- **Model PC** (IR + kamera, lebih akurat) memberi label saat bridge berjalan. OLED menampilkan "PC".
- **Model edge** (IR saja, jalan di ESP32) menggantikan otomatis saat PC atau kamera mati. OLED menampilkan "EDGE".
- ESP32 mengirim `EDGE,<label>` tiap detik. Dashboard menampilkan label model edge dan apakah sama atau beda dengan model PC. Hasil perbandingannya bagus untuk laporan: model edge lebih sederhana dan sedikit kurang akurat, tapi tetap bekerja saat PC mati.
- Setelah `python train_model.py`, `parkir_pintar/edge_model.h` diperbarui. **Upload ulang sketch ke ESP32 DevKit** setelah itu.
- Akurasi model edge dicatat di `model/metrics.json` bagian `edge`.

## 2. Alat
ESP32 DevKit, modul IR obstacle, OLED 0.96" I2C, relay 2 channel (tanpa beban), ESP32-CAM, breadboard panjang, jumper, 3 LED + 3 resistor 220-330 ohm (opsional), mobil mainan, kardus untuk maket, WiFi 2.4 GHz (hotspot HP boleh). Untuk memprogram ESP32-CAM butuh papan USB-nya (ESP32-CAM-MB) atau adaptor USB-TTL, lihat bagian 5.

## 3. Breadboard panjang
| Rel | Fungsi |
|---|---|
| Atas (+) | 3V3 dari ESP32 DevKit |
| Atas (-) | GND |
| Bawah (+) | 5V (pin VIN DevKit), hanya untuk relay |
| Bawah (-) | GND |

Sambungkan rel GND atas dan bawah dengan 1 jumper. Lubang satu rel tersambung sepanjang rel. Kolom bernomor: a-e saling tersambung, f-j saling tersambung, a-e dan f-j **tidak** tersambung (celah tengah). ESP32 DevKit ditancapkan mengangkangi celah tengah.

## 4. Kabel ESP32 DevKit (satu per satu)
| GPIO | Tujuan |
|---|---|
| 3V3 / GND / VIN | rel atas (+) / rel atas (-) / rel bawah (+) |
| 26 | IR OUT |
| 21 / 22 | OLED SDA / SCL |
| 32 / 33 | Relay IN1 / IN2 |
| 25 / 14 / 13 | LED hijau / kuning / merah (opsional) |

**Daya**
1. DevKit 3V3 -> rel atas (+)
2. DevKit GND -> rel atas (-)
3. DevKit VIN -> rel bawah (+)
4. Rel atas (-) -> rel bawah (-)

**IR obstacle**
5. VCC -> rel atas (+)
6. GND -> rel atas (-)
7. OUT -> GPIO26

**OLED**
8. VCC -> rel atas (+)
9. GND -> rel atas (-)
10. SDA -> GPIO21
11. SCL -> GPIO22

**Relay 2 channel**
12. VCC -> rel bawah (+)
13. GND -> rel bawah (-)
14. IN1 -> GPIO32
15. IN2 -> GPIO33
16. COM/NO/NC dibiarkan kosong (cukup bunyi klik dan LED modul).

**LED opsional** (GPIO -> resistor -> kaki panjang LED, kaki pendek -> GND)
17. GPIO25 -> resistor -> LED hijau -> GND
18. GPIO14 -> resistor -> LED kuning -> GND
19. GPIO13 -> resistor -> LED merah -> GND

**ESP32-CAM tidak disambung ke DevKit.** Komunikasinya lewat WiFi. Beri daya sendiri:
- Colok USB lewat papan ESP32-CAM-MB ke charger atau powerbank (disarankan), atau
- 5V ke pin 5V dan GND ke pin GND ESP32-CAM dari sumber 5V yang kuat (minimal 500 mA).
Daya lemah membuat kamera reset terus (brownout). Jangan ambil dari pin 3V3.

## 5. Memprogram ESP32-CAM (sekali saja)
Arduino IDE: board **AI Thinker ESP32-CAM** (atau "ESP32 Wrover Module"), buka `cam_server/cam_server.ino`, isi `WIFI_SSID` dan `WIFI_PASS`, lalu upload.
- Dengan papan **ESP32-CAM-MB**: colok USB, tahan tombol IO0/BOOT saat mulai upload bila perlu.
- Dengan **adaptor USB-TTL**: 5V-5V, GND-GND, TX adaptor -> U0R, RX adaptor -> U0T, dan hubungkan IO0 ke GND selama upload.
- Tanpa keduanya, ada cara komunitas memakai ESP32 DevKit sebagai adaptor: DevKit EN -> GND, DevKit GND -> GND kamera, DevKit VIN -> 5V kamera, DevKit TX0 -> U0T kamera, DevKit RX0 -> U0R kamera, IO0 kamera -> GND. Jika muncul "Connecting....." terus, tukar dua kabel TX/RX.

Setelah upload: cabut IO0 dari GND, tekan RESET, buka Serial Monitor 115200. Catat alamatnya, misalnya `http://192.168.1.50`. Buka `http://192.168.1.50/capture` di browser. Foto muncul = kamera siap. Komputer harus di WiFi yang sama.

## 6. Tata letak maket
- Kamera dipasang di atas slot menghadap ke bawah (lengkung kardus), tinggi sekitar 25-35 cm, seluruh slot masuk bingkai. Setelah dipasang **jangan digeser**.
- IR di "dinding belakang" slot menghadap mobil, jarak deteksi diatur potensio modul sekitar 5-10 cm.
- Alas slot warna polos dan berbeda dari warna mobil mainan (kontras membantu).
- OLED dan relay di sisi luar maket.

## 7. Cek sebelum colok USB
- [ ] Tidak ada 5V masuk ke pin sensor (hanya relay di 5V).
- [ ] GND atas dan bawah tersambung. DevKit mengangkangi celah tengah.
- [ ] ESP32-CAM punya catu daya sendiri dan foto `/capture` muncul di browser.

## 8. Setup komputer
```
pip install -r requirements.txt
```
Arduino IDE untuk DevKit: library **Adafruit SSD1306** dan **Adafruit GFX**, board "ESP32 Dev Module", upload `parkir_pintar/parkir_pintar.ino`. Layar OLED kosong: ganti `OLED_ADDR` ke `0x3D`. Relay terbalik: ubah `RELAY_ACTIVE_LOW`. IR terbalik: ubah `IR_ACTIVE_LOW`. Tutup Serial Monitor sebelum menjalankan Python.

## 9. Kalibrasi dan ambil data
Ganti `COM3` dengan port DevKit dan alamat kamera dengan milik Anda.
```
python calibrate.py --cam http://192.168.1.50        (slot kosong, tanpa tangan)
python collect_data.py --port COM3 --cam http://192.168.1.50 --label Kosong  --n 60
python collect_data.py --port COM3 --cam http://192.168.1.50 --label Manuver --n 60
python collect_data.py --port COM3 --cam http://192.168.1.50 --label Terisi  --n 60
```
Skenario:
- **Kosong**: slot kosong, tidak ada tangan atau bayangan di area kamera dan IR. Sisihkan sekitar 15 dari 60 jendela untuk kasus **tangan melambai di depan kamera tanpa menyentuh area IR** (tetap label Kosong). Ini mengajari model bahwa kamera saja bisa salah.
- **Manuver**: geser mobil masuk-keluar slot berulang (maju, mundur, miring), jangan berhenti lama.
- **Terisi**: mobil diam di slot, jauhkan tangan dari area kamera.

Tiap kelas sekitar 5 menit (60 jendela x 5 detik, total 180 baris). Ulangi `calibrate.py` bila kamera bergeser atau cahaya ruangan berubah banyak, lalu ambil data ulang.

## 10. Latih dan jalankan
```
python train_model.py        (juga membuat parkir_pintar/edge_model.h)
# upload ulang parkir_pintar.ino ke DevKit supaya model edge ikut masuk
python bridge.py --port COM3 --cam http://192.168.1.50
streamlit run dashboard.py
```
`train_model.py` membandingkan arsitektur (cross-validation F1) dan menyimpan `model/model.joblib`, `metrics.json`, `confusion_matrix.png`, `feature_importance.png`. Dashboard punya mode **Simulasi** tanpa hardware.

## 11. Tujuh fitur model
| Fitur | Asal | Arti |
|---|---|---|
| ir_ratio | IR | porsi 5 detik IR mendeteksi benda |
| ir_changes | IR | berapa kali IR berubah status |
| ir_longest | IR | deretan "ada benda" terpanjang |
| ir_since_change | IR | lama sejak IR terakhir berubah |
| cam_occ | Kamera | porsi gambar yang beda dari foto slot kosong |
| cam_motion | Kamera | rata-rata porsi gambar yang berubah antar foto |
| cam_motion_max | Kamera | gerakan terbesar dalam 5 detik |

Kecerahan foto diratakan (median) sebelum dibandingkan, jadi perubahan cahaya yang pelan tidak langsung dianggap kendaraan.

## 12. Tabel uji
| Kondisi | Hasil yang diharapkan |
|---|---|
| Slot kosong | KOSONG, LED hijau, relay mati, foto tanpa mobil |
| Mobil digeser masuk-keluar | MANUVER, LED kuning, relay 2 klik |
| Mobil diam di slot | TERISI, LED merah, relay 1 klik |
| Bridge dimatikan atau WiFi kamera putus | setelah 5 detik output tetap hidup mengikuti model edge, OLED berganti dari "PC" ke "EDGE" (tanpa model edge: semua output mati) |
| Model edge dan model PC dibandingkan | dashboard menampilkan "sama" atau "beda" untuk tiap prediksi |

## 13. Troubleshooting
- **`/capture` tidak terbuka**: WiFi harus 2.4 GHz, komputer di WiFi yang sama, cek alamat di Serial Monitor.
- **Kamera reset atau gambar rusak**: daya kurang. Pakai charger atau powerbank terpisah.
- **Bridge menulis "Kamera belum siap"**: tunggu sekitar 5 detik, atau cek WiFi kamera.
- **Kosong terbaca Terisi**: ulangi `calibrate.py`, kamera mungkin bergeser atau cahaya berubah banyak.
- **Compile error `pin_sccb_sda`**: ganti jadi `pin_sscb_sda` di `cam_server.ino`.
- **Port sibuk**: tutup Serial Monitor.
- **OLED tidak pernah menampilkan EDGE**: `edge_model.h` masih placeholder. Jalankan `train_model.py`, lalu upload ulang sketch.
- **Akurasi rendah**: ambil lebih banyak data Manuver dengan variasi kecepatan dan arah.

## 14. Keterbatasan 
- Prototipe 1 slot dengan mobil mainan. Metode foto dibandingkan slot kosong butuh kamera tetap, jadi tidak berlaku untuk kamera yang bergeser.
- Perubahan cahaya besar dan mendadak, atau bayangan tangan, bisa dianggap benda. Itu sebabnya ada uji ketahanan di tabel uji.
- Model PC (IR + kamera) berjalan di komputer. Model edge di ESP32 hanya memakai IR, jadi lebih sederhana dan kurang akurat. Edge Impulse (deteksi objek di ESP32-CAM) bisa jadi pengembangan lanjutan.
- Dataset kecil (210 baris) dari satu maket, sehingga akurasi 100% pada data uji bukan jaminan di kondisi nyata.
- Relay tanpa beban hanya simulasi palang atau lampu.
