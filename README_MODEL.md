# Height & Weight Detection Model - Dokumentasi

## 📋 Ringkasan Proyek

Proyek ini menggunakan Machine Learning untuk memprediksi **tinggi badan** dan **berat badan** seseorang berdasarkan pengukuran fitur tubuh. Sistem menggunakan dua model Linear Regression terpisah untuk height dan weight estimation.

## 📊 Performa Model

### Height Model
| Metrik | Training | Test |
|--------|----------|------|
| **R² Score** | 0.9222 | 0.9343 |
| **MSE** | 9.7736 | 8.5220 |
| **RMSE** | 3.1263 cm | 2.9192 cm |
| **Samples** | 800 | 200 |

### Weight Model
| Metrik | Training | Test |
|--------|----------|------|
| **R² Score** | 0.5451 | 0.5201 |
| **MSE** | 90.4452 | 80.8843 |
| **RMSE** | 9.5103 kg | 8.9936 kg |
| **Samples** | 800 | 200 |

## 🎯 Fitur Input

### Height Model (4 fitur):
1. **Armspan (Rentang Lengan)** - Jarak dari ujung jari tangan kanan ke ujung jari tangan kiri
2. **Torso (Panjang Torso)** - Panjang dari bahu ke pinggul
3. **Shoulder (Lebar Bahu)** - Jarak antara kedua bahu
4. **Hip (Lebar Pinggul)** - Lebar bagian pinggul

### Weight Model (5 fitur):
1. **Armspan** - Rentang lengan dalam cm
2. **Torso** - Panjang torso dalam cm
3. **Shoulder** - Lebar bahu dalam cm
4. **Hip** - Lebar pinggul dalam cm
5. **Height** - Tinggi badan dalam cm (dari height model atau input manual)

## 📁 File-file Penting

```
hw_detection/
├── main.py                 # Program utama dengan camera capture
├── ml_models.py           # Semua fungsi ML (training & prediction)
├── utils.py               # Fungsi utility
├── height_model.pkl       # Model height yang sudah dilatih
├── weight_model.pkl       # Model weight yang sudah dilatih
├── README_MODEL.md        # Dokumentasi ini
└── dataset/
    └── dataset.csv        # Dataset lengkap
```

## 🚀 Cara Menggunakan

### 1. Menambahkan Data Weight ke Dataset

Tambahkan kolom `berat_asli` ke file `dataset/dataset.csv`:

```csv
armspan,torso,shoulder,hip,tinggi_asli,berat_asli
163.22,46.27,33.46,14.35,157.49,55.2
175.95,48.41,35.28,16.21,176.72,68.5
...
```

### 2. Melatih Model

```python
import ml_models

# Train height model
ml_models.train_height_model()

# Train weight model
ml_models.train_weight_model()
```

### 3. Menggunakan Sistem Lengkap

```bash
python main.py
```

Sistem akan menampilkan:
- **Height estimation** (ML Height / Est Height)
- **Weight estimation** (ML Weight) - jika model weight tersedia

### 4. Input Data dengan Weight

Ketika menekan 's' atau auto-capture:
1. Input **tinggi asli** (cm)
2. Input **berat asli** (kg) - opsional

### 5. Prediksi Manual

```python
import ml_models

# Load models
height_model = ml_models.load_height_model()
weight_model = ml_models.load_weight_model()

# Prediksi height
height = ml_models.predict_height(armspan, torso, shoulder, hip, height_model)

# Prediksi weight
weight = ml_models.predict_weight(armspan, torso, shoulder, hip, actual_height, weight_model)
```

## 📈 Formula Model

### Height Model:
```
Height = 0.59×Armspan + 0.70×Torso + 0.55×Shoulder + 0.31×Hip + 11.67
```

### Weight Model:
```
Weight = -0.1135×Armspan - 0.0865×Torso + 0.7926×Shoulder + 1.0145×Hip + 0.7001×Height - 75.8771
```

## 💾 Format Dataset

File `dataset/dataset.csv` dengan format:

```csv
armspan,torso,shoulder,hip,tinggi_asli,berat_asli
163.22,46.27,33.46,14.35,157.49,55.2
175.95,48.41,35.28,16.21,176.72,68.5
...
```

**Semua nilai dalam satuan:**
- Panjang: **centimeter (cm)**
- Berat: **kilogram (kg)**

## 🔄 Workflow Lengkap

1. **Capture Data**: Gunakan `main.py` dengan webcam
2. **Input Height & Weight**: Tekan 's' untuk save data lengkap
3. **Auto Retrain**: Model otomatis dilatih ulang ketika data baru ditambahkan
4. **Real-time Estimation**: Sistem menampilkan height dan weight secara real-time
5. **Evaluate**: Lihat performa model di output training

## ⚙️ Dependencies

```
opencv-python
mediapipe
scikit-learn
numpy
tkinter (built-in)
```

## 📝 Catatan Penting

- **Height Model**: Sudah tersedia dan berfungsi
- **Weight Model**: Perlu data weight untuk training
- **Input Weight**: Opsional saat capture data
- **Fallback**: Jika model tidak tersedia, menggunakan estimasi dasar
- **Accuracy**: Weight estimation membutuhkan data yang representative

## 🎓 Improvement Ideas

1. **Body Fat %**: Tambahkan estimasi persentase lemak tubuh
2. **BMI Calculation**: Hitung BMI otomatis dari height & weight
3. **Age Estimation**: Tambahkan fitur estimasi usia
4. **Gender Detection**: Deteksi gender untuk model yang lebih akurat
5. **Multi-ethnic Models**: Model khusus untuk berbagai etnis

---

**Last Updated**: 2026-05-04
**Features**: Height & Weight Estimation

## ⚙️ Dependencies

```
opencv-python
mediapipe
scikit-learn
numpy
```

Install dengan:
```bash
pip install opencv-python mediapipe scikit-learn numpy
```

## 📝 Catatan Penting

- Model menggunakan **Linear Regression** untuk kesederhanaan dan interpretabilitas
- RMSE ~3 cm menunjukkan akurasi prediksi yang baik
- Untuk akurasi lebih tinggi, dapat mencoba model yang lebih kompleks (Random Forest, Neural Networks)
- Data harus berkualitas - pastikan pengukuran fitur tubuh akurat
- Minimum 2 sampel diperlukan untuk melatih model

## 🎓 Improvement Ideas

1. **Cross-validation**: Implementasikan k-fold cross-validation
2. **Model Selection**: Coba Random Forest, Gradient Boosting, Neural Networks
3. **Feature Engineering**: Tambah fitur rasio (e.g., shoulder/hip ratio)
4. **Outlier Detection**: Deteksi dan remove outliers dari dataset
5. **Real-time Prediction**: Integrasikan prediksi langsung di `main.py`

---

**Last Updated**: 2026-05-04
