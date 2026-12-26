# HW Estimation System — Web Version

Konversi dari Tkinter + OpenCV ke Flask Web App.
Bisa diakses dari HP di jaringan WiFi yang sama.

## Struktur Folder

```
armspan_web/
├── app.py                  ← Flask backend (jalankan ini)
├── utils.py                ← Fungsi jarak & fitur tubuh
├── ml_models.py            ← Load/train/predict model ML
├── requirements.txt
├── marker_aruco/
│   └── marker_config.py   ← Ukuran marker (default: 10 cm)
├── dataset/
│   └── dataset.csv        ← (otomatis dibuat saat simpan data)
├── height_model.pkl        ← (otomatis dibuat setelah training)
├── weight_model.pkl        ← (otomatis dibuat setelah training)
└── templates/
    └── index.html          ← UI web
```

## Cara Install & Jalankan

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Opsional) Salin dataset & model yang sudah ada
```bash
cp /path/lama/dataset/dataset.csv  dataset/
cp /path/lama/height_model.pkl     .
cp /path/lama/weight_model.pkl     .
```

### 3. Jalankan server
```bash
python app.py
```

Server berjalan di: http://localhost:5000

### 4. Akses dari HP
Pastikan HP dan komputer terhubung ke WiFi yang sama, lalu buka browser di HP dan ketik:
```
http://<IP-KOMPUTER>:5000
```
Contoh: http://192.168.1.5:5000

Untuk tahu IP komputer:
- Windows: jalankan `ipconfig` di CMD
- Linux/Mac: jalankan `ip addr` atau `ifconfig`

## Fitur

- 📷 **Live Camera** — deteksi real-time via webcam, countdown 5 detik
- 🖼 **Upload Gambar** — analisis foto yang sudah diambil
- 📸 **Ambil Foto** — langsung dari kamera HP (mobile)
- 💾 **Simpan Dataset** — otomatis retrain model setelah simpan
- 📊 **Status Model** — lihat kondisi ML model dan jumlah dataset

## Catatan

- Marker ArUco harus dicetak ukuran **10×10 cm** (atau sesuaikan `MARKER_SIZE_CM` di `marker_aruco/marker_config.py`)
- Model ML aktif setelah minimal **2 data** tersimpan di dataset
- Untuk akses HP, pastikan firewall PC tidak memblokir port 5000
