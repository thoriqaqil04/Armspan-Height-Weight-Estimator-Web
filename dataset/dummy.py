import csv
import random

def generate_dataset(file_name, num_rows):
    header = ['armspan', 'torso', 'shoulder', 'hip', 'tinggi_asli', 'berat_asli']
    
    with open(file_name, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        
        for _ in range(num_rows):
            # 1. Tinggi Badan (150cm - 190cm)
            tinggi = round(random.uniform(150.0, 190.0), 2)
            tinggi_m = tinggi / 100  # Konversi ke meter untuk hitung BMI
            
            # 2. Parameter Tubuh (Rasio Dasar + Noise)
            armspan = round(tinggi * random.uniform(0.96, 1.04), 2)
            torso = round(tinggi * random.uniform(0.26, 0.30), 2)
            
            # Bahu dan Pinggul kita buat variasi lebih besar untuk simulasi tipe tubuh
            # (Ectomorph, Mesomorph, Endomorph)
            r_shoulder = random.uniform(0.18, 0.23)
            r_hip = random.uniform(0.10, 0.15)
            
            shoulder = round(tinggi * r_shoulder, 2)
            hip = round(tinggi * r_hip, 2)
            
            # 3. Logika Berat Badan (BMI + Frame Size Factor)
            # Tentukan BMI dasar antara 17 (kurus) sampai 30 (berisi)
            bmi_base = random.uniform(17.5, 28.5)
            
            # Berat dasar dari BMI
            berat_dasar = bmi_base * (tinggi_m ** 2)
            
            # Tambahan faktor berat dari lebar bahu dan pinggul
            # Semakin lebar bahu/pinggul dibanding rata-rata, semakin berat
            frame_factor = ((r_shoulder - 0.20) * 2) + ((r_hip - 0.12) * 3)
            berat_final = berat_dasar * (1 + frame_factor)
            
            berat_asli = round(berat_final, 1)
            
            writer.writerow([armspan, torso, shoulder, hip, tinggi, berat_asli])

    print(f"✅ Berhasil membuat {num_rows} data dengan Berat Badan di {file_name}")

# Jalankan
generate_dataset('dataset_berat_1000.csv', 1000)