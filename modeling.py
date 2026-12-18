
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================
# 1. MEMBACA DATASET
# =====================================

df = pd.read_csv("data/AmesHousing.csv")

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
# 2. PEMBAGIAN FITUR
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
# 3. PREPROCESSING NUMERIK
# =====================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# =====================================
# 4. PREPROCESSING KATEGORIKAL
# =====================================

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# =====================================
# 5. TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Jumlah data training:", len(X_train))
print("Jumlah data testing:", len(X_test))


# =====================================
# 6. MEMBUAT PIPELINE KNN
# =====================================

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("knn", KNeighborsRegressor())
])


# =====================================
# 7. MENCARI NILAI K TERBAIK
# =====================================

parameter_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 13, 15, 17, 19],
    "knn__weights": ["uniform", "distance"]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

print("\nSedang melakukan training dan tuning KNN...")

grid_search.fit(X_train, y_train)


# =====================================
# 8. HASIL CROSS VALIDATION
# =====================================

print("\n===== HASIL TUNING KNN =====")

results = pd.DataFrame(grid_search.cv_results_)

results["RMSE"] = -results["mean_test_score"]

results = results[
    ["param_knn__n_neighbors", "param_knn__weights", "RMSE"]
].sort_values("RMSE")

print(results.to_string(index=False))

best_model = grid_search.best_estimator_

print("\nParameter terbaik:")
print(grid_search.best_params_)

print("RMSE Cross Validation Terbaik:",
      -grid_search.best_score_)


# =====================================
# 9. EVALUASI DATA TESTING
# =====================================

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


print("\n===== EVALUASI MODEL KNN =====")

print(f"MAE  : ${mae:,.2f}")
print(f"MSE  : ${mse:,.2f}")
print(f"RMSE : ${rmse:,.2f}")
print(f"R2   : {r2:.4f}")
print(f"R2 % : {r2 * 100:.2f}%")


# =====================================
# 10. MENYIMPAN MODEL
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/knn_model.pkl")

print("\nModel berhasil disimpan!")
print("Lokasi: models/knn_model.pkl")

# =====================================
# 11. CONTOH PREDIKSI
# =====================================

contoh_data = X_test.iloc[[0]]

hasil_prediksi = best_model.predict(contoh_data)[0]

harga_asli = y_test.iloc[0]

print("\n===== CONTOH PREDIKSI =====")

print(f"Harga sebenarnya : ${harga_asli:,.2f}")
print(f"Hasil prediksi   : ${hasil_prediksi:,.2f}")
print(f"Selisih harga    : ${abs(harga_asli - hasil_prediksi):,.2f}")

print("\nMODELING SELESAI!")
