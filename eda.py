
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Konfigurasi tampilan
sns.set_theme(style="whitegrid")

# Membaca dataset
df = pd.read_csv("data/AmesHousing.csv")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS - AMES HOUSING")
print("=" * 50)

# =====================================
# 1. DISTRIBUSI HARGA RUMAH
# =====================================

plt.figure(figsize=(10, 5))

sns.histplot(
    df["SalePrice"],
    bins=40,
    kde=True
)

plt.title("Distribusi Harga Rumah")
plt.xlabel("Harga Rumah (USD)")
plt.ylabel("Frekuensi")
plt.tight_layout()
plt.savefig("data/eda_1_distribusi_harga.png")
plt.show()


# =====================================
# 2. HUBUNGAN LUAS RUMAH DAN HARGA
# =====================================

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=df,
    x="Gr Liv Area",
    y="SalePrice",
    alpha=0.6
)

plt.title("Hubungan Luas Rumah dengan Harga")
plt.xlabel("Luas Rumah (Square Feet)")
plt.ylabel("Harga Rumah (USD)")
plt.tight_layout()
plt.savefig("data/eda_2_luas_dan_harga.png")
plt.show()


# =====================================
# 3. KORELASI ANTAR FITUR NUMERIK
# =====================================

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(16, 12))

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    annot=False,
    linewidths=0.3
)

plt.title("Correlation Heatmap Ames Housing")
plt.tight_layout()
plt.savefig("data/eda_3_correlation.png")
plt.show()


# =====================================
# 4. KUALITAS RUMAH DAN HARGA
# =====================================

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Overall Qual",
    y="SalePrice"
)

plt.title("Kualitas Rumah terhadap Harga")
plt.xlabel("Overall Quality")
plt.ylabel("Harga Rumah (USD)")
plt.tight_layout()
plt.savefig("data/eda_4_kualitas_harga.png")
plt.show()


# =====================================
# 5. TAHUN PEMBANGUNAN RUMAH
# =====================================

plt.figure(figsize=(10, 5))

sns.histplot(
    df["Year Built"],
    bins=30,
    kde=True
)

plt.title("Distribusi Tahun Pembangunan Rumah")
plt.xlabel("Tahun Pembangunan")
plt.ylabel("Frekuensi")
plt.tight_layout()
plt.savefig("data/eda_5_tahun_pembangunan.png")
plt.show()


# =====================================
# 6. KORELASI FITUR DENGAN TARGET
# =====================================

correlation = (
    numeric_df.corr()["SalePrice"]
    .drop("SalePrice")
    .sort_values(ascending=False)
)

print("\nKORELASI FITUR DENGAN SALEPRICE")
print(correlation.head(15))

print("\nEDA SELESAI!")
