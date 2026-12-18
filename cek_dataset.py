
import pandas as pd
import os

# Lokasi dataset
file_path = "data/AmesHousing.csv"

# Periksa keberadaan file
if not os.path.exists(file_path):
    print("Dataset tidak ditemukan!")
    print("Pastikan AmesHousing.csv berada di folder data.")
    exit()

# Membaca dataset
df = pd.read_csv(file_path)

print("=" * 50)
print("PEMERIKSAAN DATASET AMES HOUSING")
print("=" * 50)

# Informasi dataset
print("\n1. DIMENSI DATASET")
print("Jumlah baris :", df.shape[0])
print("Jumlah kolom :", df.shape[1])

# Lima data pertama
print("\n2. LIMA DATA PERTAMA")
print(df.head())

# Informasi tipe data
print("\n3. INFORMASI DATASET")
df.info()

# Statistik deskriptif
print("\n4. STATISTIK DESKRIPTIF")
print(df.describe())

# Missing values
print("\n5. MISSING VALUES")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)

# Pemeriksaan target
print("\n6. TARGET PREDIKSI")
if "SalePrice" in df.columns:
    print(df["SalePrice"].describe())
else:
    print("Kolom SalePrice tidak ditemukan!")

# Duplikasi
print("\n7. DATA DUPLIKAT")
print("Jumlah duplikat:", df.duplicated().sum())

print("\nPEMERIKSAAN SELESAI")
