# ================================================================
# CAR PRICE MODEL TRAINING (WITH CAR TYPE ONLY)
# ================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import joblib

# ------------------------------------------------
# 1️⃣ Load preprocessed data
# ------------------------------------------------
df = pd.read_csv("preprocessed_data.csv")

# ------------------------------------------------
# 2️⃣ Add Derived Feature: Car Age (if "year" exists)
# ------------------------------------------------
if "year" in df.columns:
    df["car_age"] = 2025 - df["year"]

# ------------------------------------------------
# 3️⃣ Add Placeholder for Car Type (since images not in training data)
# ------------------------------------------------
np.random.seed(42)
df["car_type"] = np.random.choice(
    ["SUV", "Sedan", "Sports Car", "Truck", "Van"], len(df)
)

# ------------------------------------------------
# 4️⃣ Define Features (X) and Target (y)
# ------------------------------------------------
X = df.drop("log_msrp", axis=1)
y = df["log_msrp"]

# ------------------------------------------------
# 5️⃣ Encode Categorical Columns
# ------------------------------------------------
X = pd.get_dummies(X, drop_first=True)

# ------------------------------------------------
# 6️⃣ Train/Test Split
# ------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------
# 7️⃣ Pipeline (Scaling + Polynomial + Ridge)
# ------------------------------------------------
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("ridge", Ridge(alpha=1.0))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
cv_score = cross_val_score(pipeline, X, y, cv=5, scoring="r2").mean()

print(f"✅ Model trained successfully!")
print(f"📈 R² Score (test): {r2:.3f}")
print(f"📊 Cross-validated R²: {cv_score:.3f}")

# ------------------------------------------------
# 8️⃣ Save Model & Features
# ------------------------------------------------
joblib.dump(pipeline, "car_price_model.pkl")
joblib.dump(list(X.columns), "model_features.pkl")

print("💾 Model and feature list saved successfully.")
