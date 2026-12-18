
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# =====================================
# 1. MEMBACA DATASET
# =====================================

df = pd.read_csv("data/AmesHousing.csv")

print("Jumlah data awal:", df.shape)


# =====================================
# 2. MEMILIH FITUR
# =====================================

features = [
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

target = "SalePrice"

X = df[features].copy()
y = df[target].copy()


# =====================================
# 3. MEMISAHKAN FITUR NUMERIK
# DAN KATEGORIKAL
# =====================================

numeric_features = [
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
    "Lot Area"
]

categorical_features = [
    "Kitchen Qual",
    "Neighborhood"
]


# =====================================
# 4. PIPELINE NUMERIK
# =====================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# =====================================
# 5. PIPELINE KATEGORIKAL
# =====================================

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# =====================================
# 6. COLUMN TRANSFORMER
# =====================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# =====================================
# 7. SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =====================================
# 8. FIT DAN TRANSFORM
# =====================================

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# =====================================
# 9. HASIL PREPROCESSING
# =====================================

print("\n===== HASIL PREPROCESSING =====")

print("Jumlah seluruh data:", len(df))

print("Data Training:", X_train.shape[0])
print("Data Testing:", X_test.shape[0])

print("Jumlah fitur sebelum encoding:", X.shape[1])

print("Jumlah fitur setelah encoding:",
      X_train_processed.shape[1])

print("\nMissing value pada data awal:")
print(X.isnull().sum())

print("\nMissing value setelah preprocessing:")
print("Training:", X_train_processed.shape)
print("Testing:", X_test_processed.shape)

print("\nPreprocessing berhasil!")
