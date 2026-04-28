"""
generate_dataset.py
-------------------
Generates a realistic synthetic eBay-style thrift/resale dataset and trains
the pricing ML model. Run this once before launching the app.

Usage:
    python data/generate_dataset.py
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)
N = 3000

# ── Category definitions ──────────────────────────────────────────────────────
CATEGORIES = {
    "Clothing": {
        "brands": ["Levi's", "Zara", "H&M", "Nike", "Adidas", "Gap", "Gucci",
                   "Prada", "Patagonia", "North Face", "Uniqlo", "Ralph Lauren"],
        "base_price": 25,
        "brand_mult": {"Gucci": 8, "Prada": 7, "Ralph Lauren": 3,
                       "Patagonia": 2.5, "North Face": 2.5, "Nike": 2,
                       "Adidas": 1.8, "Levi's": 1.5, "Uniqlo": 1.2,
                       "Gap": 1.0, "Zara": 1.0, "H&M": 0.8},
    },
    "Electronics": {
        "brands": ["Apple", "Samsung", "Sony", "Bose", "Dell", "HP",
                   "Lenovo", "Canon", "Nikon", "JBL", "LG", "Asus"],
        "base_price": 80,
        "brand_mult": {"Apple": 5, "Sony": 3, "Bose": 3, "Samsung": 2.5,
                       "Canon": 2.5, "Nikon": 2.5, "Dell": 2, "HP": 1.8,
                       "Lenovo": 1.8, "LG": 1.5, "Asus": 1.5, "JBL": 1.3},
    },
    "Shoes": {
        "brands": ["Nike", "Adidas", "New Balance", "Vans", "Converse",
                   "Jordan", "Yeezy", "Timberland", "Dr. Martens", "Reebok",
                   "Puma", "Skechers"],
        "base_price": 40,
        "brand_mult": {"Jordan": 4, "Yeezy": 5, "Nike": 3, "Adidas": 2.5,
                       "New Balance": 2, "Dr. Martens": 2, "Timberland": 1.8,
                       "Vans": 1.5, "Converse": 1.3, "Reebok": 1.2,
                       "Puma": 1.1, "Skechers": 0.8},
    },
    "Bags": {
        "brands": ["Louis Vuitton", "Coach", "Kate Spade", "Michael Kors",
                   "Tory Burch", "Fossil", "Herschel", "JanSport",
                   "Fjallraven", "Longchamp", "Mansur Gavriel", "Vera Bradley"],
        "base_price": 60,
        "brand_mult": {"Louis Vuitton": 10, "Mansur Gavriel": 4, "Coach": 3,
                       "Longchamp": 2.5, "Kate Spade": 2.5, "Tory Burch": 2.5,
                       "Michael Kors": 2, "Fossil": 1.5, "Fjallraven": 1.5,
                       "Herschel": 1.2, "Vera Bradley": 1.0, "JanSport": 0.8},
    },
    "Books": {
        "brands": ["First Edition", "Hardcover", "Paperback", "Signed Copy",
                   "Vintage", "Textbook", "Graphic Novel", "Limited Edition",
                   "Rare Print", "Ex-Library", "Book Club", "Mass Market"],
        "base_price": 8,
        "brand_mult": {"Signed Copy": 5, "First Edition": 4, "Rare Print": 4,
                       "Limited Edition": 3, "Vintage": 2.5, "Hardcover": 1.5,
                       "Textbook": 2, "Graphic Novel": 1.5, "Paperback": 1.0,
                       "Book Club": 0.8, "Mass Market": 0.7, "Ex-Library": 0.6},
    },
    "Home & Kitchen": {
        "brands": ["Le Creuset", "KitchenAid", "Vitamix", "Cuisinart",
                   "Instant Pot", "Dyson", "Roomba", "OXO", "All-Clad",
                   "Lodge", "Staub", "IKEA"],
        "base_price": 35,
        "brand_mult": {"Le Creuset": 5, "Vitamix": 4, "All-Clad": 4,
                       "Staub": 3.5, "KitchenAid": 3, "Dyson": 3, "Roomba": 2.5,
                       "Cuisinart": 2, "Instant Pot": 1.5, "Lodge": 1.5,
                       "OXO": 1.2, "IKEA": 0.7},
    },
}

CONDITIONS = ["Like New", "Excellent", "Good", "Fair", "Poor"]
COND_MULT  = {"Like New": 1.0, "Excellent": 0.85, "Good": 0.65,
               "Fair": 0.45, "Poor": 0.25}

SIZES = ["XS", "S", "M", "L", "XL", "XXL", "One Size",
         "6", "7", "8", "9", "10", "11", "12",
         "N/A"]


def generate_row():
    cat  = np.random.choice(list(CATEGORIES.keys()))
    info = CATEGORIES[cat]
    brand = np.random.choice(info["brands"])
    condition = np.random.choice(CONDITIONS, p=[0.15, 0.30, 0.35, 0.15, 0.05])
    age_years = np.random.exponential(3)           # 0-15 yrs roughly
    age_years = min(age_years, 20)
    age_mult  = max(0.3, 1 - 0.04 * age_years)    # older → cheaper

    # photos help sell
    num_photos = np.random.randint(1, 13)
    photo_mult = 0.85 + 0.015 * num_photos

    # seller experience
    seller_feedback = np.random.randint(0, 5000)
    feedback_mult   = 1 + 0.08 * np.log1p(seller_feedback / 500)

    # free shipping boosts apparent price by ~5 %
    free_shipping = np.random.random() < 0.55
    shipping_mult = 1.05 if free_shipping else 1.0

    size = np.random.choice(SIZES)

    base  = info["base_price"]
    bmult = info["brand_mult"][brand]
    cmult = COND_MULT[condition]

    price = (base * bmult * cmult * age_mult
             * photo_mult * feedback_mult * shipping_mult)
    noise = np.random.normal(1.0, 0.12)
    price = max(1.0, price * noise)

    return {
        "category":        cat,
        "brand":           brand,
        "condition":       condition,
        "age_years":       round(age_years, 1),
        "num_photos":      num_photos,
        "seller_feedback": seller_feedback,
        "free_shipping":   int(free_shipping),
        "size":            size,
        "sale_price":      round(price, 2),
    }


def main():
    print("Generating dataset …")
    rows = [generate_row() for _ in range(N)]
    df = pd.DataFrame(rows)

    os.makedirs("data",   exist_ok=True)
    os.makedirs("models", exist_ok=True)

    df.to_csv("data/thrift_listings.csv", index=False)
    print(f"  Saved {len(df)} rows → data/thrift_listings.csv")
    print(df.describe())

    # ── Feature engineering ──────────────────────────────────────────────────
    cat_features  = ["category", "brand", "condition", "size"]
    num_features  = ["age_years", "num_photos", "seller_feedback", "free_shipping"]

    X = df[cat_features + num_features]
    y = np.log1p(df["sale_price"])   # log-transform for better regression

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=-1), cat_features),
        ("num", StandardScaler(), num_features),
    ])

    # ── Train three models; pick best ────────────────────────────────────────
    models = {
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
        "Ridge": Ridge(alpha=1.0),
    }

    results = {}
    print("\nTraining models …")
    for name, mdl in models.items():
        pipe = Pipeline([("pre", preprocessor), ("mdl", mdl)])
        cv   = cross_val_score(pipe, X_train, y_train,
                               cv=5, scoring="neg_mean_absolute_error")
        results[name] = {"pipe": pipe, "cv_mae": -cv.mean()}
        print(f"  {name}: CV MAE = {-cv.mean():.4f} (log-scale)")

    best_name = min(results, key=lambda k: results[k]["cv_mae"])
    print(f"\nBest model: {best_name}")

    best_pipe = results[best_name]["pipe"]
    best_pipe.fit(X_train, y_train)

    y_pred   = best_pipe.predict(X_test)
    mae_log  = mean_absolute_error(y_test, y_pred)
    mae_usd  = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))
    r2       = r2_score(y_test, y_pred)

    print(f"\nTest set performance ({best_name}):")
    print(f"  MAE (log): {mae_log:.4f}")
    print(f"  MAE ($):   ${mae_usd:.2f}")
    print(f"  R²:        {r2:.4f}")

    # Save model + metadata
    meta = {
        "model":        best_pipe,
        "cat_features": cat_features,
        "num_features": num_features,
        "all_features": cat_features + num_features,
        "categories":   list(CATEGORIES.keys()),
        "brands":       {cat: list(CATEGORIES[cat]["brands"])
                         for cat in CATEGORIES},
        "conditions":   CONDITIONS,
        "sizes":        SIZES,
        "test_mae_usd": round(mae_usd, 2),
        "test_r2":      round(r2, 4),
        "model_name":   best_name,
        "all_models":   {k: {"cv_mae": round(v["cv_mae"], 4)}
                         for k, v in results.items()},
    }
    with open("models/pricer_model.pkl", "wb") as f:
        pickle.dump(meta, f)
    print("\nModel saved → models/pricer_model.pkl")

    # Also save all-models comparison for writeup
    comparison = pd.DataFrame([
        {"Model": k, "CV_MAE_log": round(v["cv_mae"], 4)}
        for k, v in results.items()
    ])
    comparison.to_csv("data/model_comparison.csv", index=False)
    print("Model comparison saved → data/model_comparison.csv")


if __name__ == "__main__":
    main()
