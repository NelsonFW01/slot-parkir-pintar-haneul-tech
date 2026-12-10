"""
calibrate.py - Simpan foto referensi "slot KOSONG".

Kosongkan slot (tidak ada mobil, tangan, atau bayangan), pastikan kamera sudah terpasang di posisi
final, lalu jalankan:
    python calibrate.py --cam http://192.168.1.50

Ulangi jika kamera bergeser atau pencahayaan ruangan berubah banyak.
"""
import argparse
import time

import camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", required=True, help="alamat ESP32-CAM, mis. http://192.168.1.50")
    ap.add_argument("--n", type=int, default=15, help="jumlah foto yang dirata-ratakan")
    args = ap.parse_args()

    frames, jpg = [], None
    print("Mengambil foto slot kosong... jangan ada yang bergerak di depan kamera.")
    for i in range(args.n):
        try:
            jpg = camera.fetch_jpeg(args.cam)
            frames.append(camera.to_array(jpg))
            print(f"  foto {i + 1}/{args.n} ok")
        except Exception as e:
            print(f"  foto {i + 1} gagal: {e}")
        time.sleep(0.4)
    if len(frames) < max(3, args.n // 2):
        raise SystemExit("Terlalu banyak foto gagal. Cek alamat kamera dan WiFi.")
    camera.save_reference(frames)
    if jpg:
        import os
        os.makedirs("data", exist_ok=True)
        with open("data/reference.jpg", "wb") as f:
            f.write(jpg)
    print(f"Referensi tersimpan: {camera.REF_PATH} (foto contoh: data/reference.jpg)")


if __name__ == "__main__":
    main()
