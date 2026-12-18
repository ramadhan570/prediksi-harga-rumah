
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =========================
# KONFIGURASI
# =========================

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="wide"
)

DATA_PATH = BASE_DIR / "data" / "AmesHousing.csv"
MODEL_PATH = BASE_DIR / "models" / "knn_model.pkl"

FEATURES = [
    "Overall Qual",
    "Gr Liv Area",
    "Garage Cars",
    "Garage Area",
    "Total Bsmt SF",
    "1st Flr SF",
    "Year Built",
    "Year Remod/Add",
    "Full Bath",
    "Bedroom AbvGr",
    "TotRms AbvGrd",
    "Lot Area",
    "Kitchen Qual",
    "Neighborhood"
]

# =========================
# LOAD DATA DAN MODEL
# =========================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
model = load_model()

# =========================
# SIDEBAR
# =========================

st.sidebar.title("🏠 HousePrice AI")
st.sidebar.caption("Aplikasi Prediksi Harga Rumah")

menu = st.sidebar.radio(
    "Navigasi",
    [
        "Beranda",
        "Dataset",
        "Exploratory Data Analysis",
        "Evaluasi Model",
        "Prediksi Harga",
        "Kesimpulan dan Saran"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Model Machine Learning: "
    "K-Nearest Neighbors Regression"
)

# =========================
# BERANDA
# =========================

if menu == "Beranda":

    st.title("🏠 Prediksi Harga Rumah")
    st.markdown("""
**Dibuat oleh:** Maulana Ilham Ramadhan

**Nim:** 241011402006

**Dosen Pengampu:** Farizi Ilham

**Proyek Machine Learning — Prediksi Harga Rumah**
""")
    st.write(
        "Aplikasi prediksi harga rumah menggunakan "
        "algoritma K-Nearest Neighbors Regression."
    )

    st.image(
        "https://images.unsplash.com/photo-1564013799919-ab600027ffc6",
        use_container_width=True
    )

    st.subheader("Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Data", f"{len(df):,}")
    col2.metric("Jumlah Kolom", len(df.columns))
    col3.metric("Algoritma", "KNN")

    st.subheader("Performa Model")

    col1, col2 = st.columns(2)

    col1.metric("R² Score", "87.84%")
    col2.metric("RMSE", "$31,218.90")

    st.markdown("""
    ### Tentang Aplikasi

    Aplikasi ini dibuat untuk memperkirakan harga
    rumah berdasarkan karakteristik bangunan dan
    lokasi menggunakan dataset Ames Housing.
    """)

# =========================
# DATASET
# =========================

elif menu == "Dataset":

    st.title("📊 Dataset Ames Housing")

    st.write(
        "Dataset yang digunakan dalam proses "
        "pelatihan model prediksi harga rumah."
    )

    col1, col2 = st.columns(2)

    col1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    col2.metric("Jumlah Kolom", df.shape[1])

    st.subheader("Preview Dataset")

    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Statistik Harga Rumah")

    st.write(df["SalePrice"].describe())

# =========================
# EDA
# =========================

elif menu == "Exploratory Data Analysis":

    st.title("📈 Exploratory Data Analysis")

    st.subheader("Distribusi Harga Rumah")

    st.bar_chart(
        df["SalePrice"].value_counts(
            bins=30
        ).sort_index()
    )

    st.subheader("Hubungan Luas Rumah dan Harga")

    st.scatter_chart(
        df,
        x="Gr Liv Area",
        y="SalePrice"
    )

    st.subheader("Hubungan Kualitas Rumah dan Harga")

    kualitas = (
        df.groupby("Overall Qual")["SalePrice"]
        .mean()
    )

    st.line_chart(kualitas)

    st.subheader("Hubungan Tahun Pembangunan dan Harga")

    tahun = (
        df.groupby("Year Built")["SalePrice"]
        .mean()
    )

    st.line_chart(tahun)

# =========================
# EVALUASI MODEL
# =========================

elif menu == "Evaluasi Model":

    st.title("📋 Evaluasi Model KNN")

    st.write(
        "Berikut merupakan hasil pengujian "
        "model menggunakan data testing."
    )

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    col1.metric("MAE", "$17,801.08")
    col2.metric("MSE", "$974,619,552.53")
    col3.metric("RMSE", "$31,218.90")
    col4.metric("R² Score", "87.84%")

    st.subheader("Parameter Terbaik")

    st.write({
        "n_neighbors": 9,
        "weights": "distance"
    })

    st.subheader("Cross Validation")

    st.write("RMSE terbaik: $27,609.31")

    st.success(
        "Model KNN berhasil dilatih dan dievaluasi."
    )

# =========================
# PREDIKSI HARGA
# =========================

elif menu == "Prediksi Harga":

    st.title("🔮 Prediksi Harga Rumah")

    st.write(
        "Masukkan spesifikasi rumah untuk "
        "memperkirakan harga jualnya."
    )

    with st.form("form_prediksi"):

        st.subheader("Informasi Rumah")

        col1, col2 = st.columns(2)

        with col1:

            overall_qual = st.slider(
                "Kualitas Rumah (1-10)",
                1, 10, 5
            )

            gr_liv_area = st.number_input(
                "Luas Rumah (sq ft)",
                min_value=300,
                max_value=10000,
                value=1500
            )

            garage_cars = st.number_input(
                "Kapasitas Garasi (mobil)",
                min_value=0,
                max_value=5,
                value=2
            )

            garage_area = st.number_input(
                "Luas Garasi (sq ft)",
                min_value=0,
                max_value=2000,
                value=400
            )

            total_bsmt_sf = st.number_input(
                "Luas Basement (sq ft)",
                min_value=0,
                max_value=5000,
                value=800
            )

            first_flr_sf = st.number_input(
                "Luas Lantai Pertama (sq ft)",
                min_value=300,
                max_value=5000,
                value=1000
            )

            year_built = st.number_input(
                "Tahun Dibangun",
                min_value=1800,
                max_value=2026,
                value=2000
            )

        with col2:

            year_remod = st.number_input(
                "Tahun Renovasi",
                min_value=1800,
                max_value=2026,
                value=2005
            )

            full_bath = st.number_input(
                "Jumlah Kamar Mandi",
                min_value=0,
                max_value=5,
                value=2
            )

            bedroom = st.number_input(
                "Jumlah Kamar Tidur",
                min_value=0,
                max_value=10,
                value=3
            )

            total_rooms = st.number_input(
                "Jumlah Ruangan",
                min_value=2,
                max_value=20,
                value=6
            )

            lot_area = st.number_input(
                "Luas Tanah (sq ft)",
                min_value=500,
                max_value=100000,
                value=8000
            )

            kitchen_options = sorted(
                df["Kitchen Qual"].dropna().unique()
            )

            kitchen_qual = st.selectbox(
                "Kualitas Dapur",
                kitchen_options
            )

            neighborhood_options = sorted(
                df["Neighborhood"].dropna().unique()
            )

            neighborhood = st.selectbox(
                "Lingkungan Rumah",
                neighborhood_options
            )

        submitted = st.form_submit_button(
            "🔍 Prediksi Harga Rumah",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Overall Qual": overall_qual,
            "Gr Liv Area": gr_liv_area,
            "Garage Cars": garage_cars,
            "Garage Area": garage_area,
            "Total Bsmt SF": total_bsmt_sf,
            "1st Flr SF": first_flr_sf,
            "Year Built": year_built,
            "Year Remod/Add": year_remod,
            "Full Bath": full_bath,
            "Bedroom AbvGr": bedroom,
            "TotRms AbvGrd": total_rooms,
            "Lot Area": lot_area,
            "Kitchen Qual": kitchen_qual,
            "Neighborhood": neighborhood
        }], columns=FEATURES)

        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("Hasil Prediksi")

        st.success(
            f"Perkiraan Harga Rumah: ${prediction:,.2f}"
        )

        st.caption(
            "Harga dalam USD berdasarkan dataset Ames Housing."
        )


# =========================
# KESIMPULAN DAN SARAN
# =========================

elif menu == "Kesimpulan dan Saran":

    st.title("📝 Kesimpulan dan Saran")

    st.write(
        "Ringkasan hasil pengembangan aplikasi "
        "prediksi harga rumah menggunakan algoritma "
        "K-Nearest Neighbors Regression."
    )

    st.divider()

    # KESIMPULAN
    st.header("1. Kesimpulan")

    st.markdown("""
    Berdasarkan hasil pengembangan dan pengujian,
    dapat disimpulkan bahwa:

    - Dataset Ames Housing terdiri dari 2.930 data
      rumah dan 82 kolom.
    - Model yang digunakan adalah K-Nearest Neighbors
      Regression (KNN).
    - Proses preprocessing menghasilkan 44 fitur
      setelah encoding.
    - Parameter terbaik adalah 9 tetangga terdekat
      dengan pembobotan berdasarkan jarak.
    - Model memperoleh nilai R² sebesar 87,84%.
    - Aplikasi berhasil melakukan prediksi harga rumah
      berdasarkan karakteristik rumah yang dimasukkan.
    """)

    st.divider()

    # PERBANDINGAN
    st.header("2. Perbandingan Ringkas")

    st.write(
        "Berikut perbandingan hasil Cross Validation "
        "dan pengujian menggunakan data Testing."
    )

    comparison = pd.DataFrame({
        "Pengujian": [
            "Cross Validation",
            "Data Testing"
        ],
        "RMSE": [
            27609.31,
            31218.90
        ],
        "Keterangan": [
            "Evaluasi selama pencarian parameter",
            "Evaluasi pada data yang tidak digunakan training"
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "$17,801.08")
    col2.metric("RMSE Testing", "$31,218.90")
    col3.metric("R² Score", "87.84%")

    st.info(
        "RMSE Cross Validation lebih rendah daripada "
        "RMSE Testing. Hal ini menunjukkan bahwa "
        "kesalahan prediksi pada data pengujian sedikit "
        "lebih besar dibandingkan rata-rata validasi silang."
    )

    st.divider()

    # SARAN BISNIS
    st.header("3. Saran Bisnis")

    st.markdown("""
    Aplikasi prediksi harga rumah ini berpotensi
    dimanfaatkan dalam bidang properti, antara lain:

    **a. Untuk Penjual Rumah**

    Membantu penjual memperoleh gambaran awal mengenai
    estimasi harga rumah berdasarkan spesifikasi properti.

    **b. Untuk Pembeli Rumah**

    Memberikan referensi harga sebagai bahan
    pertimbangan sebelum membeli rumah.

    **c. Untuk Agen Properti**

    Membantu proses analisis awal dalam memberikan
    estimasi harga kepada calon pelanggan.

    **d. Pengembangan Layanan Digital**

    Aplikasi dapat dikembangkan menjadi layanan
    estimasi harga properti berbasis web yang dapat
    diakses oleh masyarakat.
    """)

    st.divider()

    # KETERBATASAN
    st.header("4. Keterbatasan Model")

    st.markdown("""
    Meskipun model memperoleh nilai R² sebesar 87,84%,
    masih terdapat beberapa keterbatasan:

    1. Dataset yang digunakan adalah Ames Housing,
       sehingga karakteristik rumah dan lokasi berasal
       dari wilayah Ames, Iowa, Amerika Serikat.

    2. Harga prediksi menggunakan satuan USD,
       bukan Rupiah.

    3. Model hanya menggunakan 14 fitur terpilih
       dari keseluruhan kolom dataset.

    4. Harga properti dapat berubah karena kondisi
       pasar, inflasi, lokasi, dan faktor ekonomi lainnya.

    5. Hasil prediksi merupakan estimasi model,
       bukan harga jual pasti atau penilaian resmi properti.

    6. Performa model pada wilayah atau pasar properti
       lain belum tentu sama.
    """)

    st.warning(
        "Hasil prediksi sebaiknya digunakan sebagai "
        "referensi awal dan tetap mempertimbangkan "
        "kondisi pasar properti sebenarnya."
    )

    st.divider()

    st.caption(
        "Proyek Prediksi Harga Rumah | "
        "Machine Learning dengan K-Nearest Neighbors Regression"
    )
