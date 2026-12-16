# 10 - comparing OLS, ridge and boosting, then building the brand ladder
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

SEED = 810

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def main():
    """comparing the models and building the brand ladder"""
    df = pd.read_csv(PROC / "products_clean.csv")
    mat = pd.read_csv(PROC / "ingredient_matrix.csv")
    df = df.merge(mat, on="product_id").dropna(subset=["size_oz", "log_price"]).reset_index(drop=True)

    ing_cols = [c for c in mat.columns if c != "product_id"]
    cats = pd.get_dummies(df["secondary_category"], drop_first=True).astype(float)
    X = np.column_stack([df[ing_cols].values.astype(float),
                         df["log_size"].values.reshape(-1, 1), cats.values])
    y = df["log_price"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

    models = {"OLS": LinearRegression(),
              "Ridge (CV alpha)": RidgeCV(alphas=np.logspace(-2, 3, 20)),
              "Gradient boosting": GradientBoostingRegressor(random_state=SEED)}
    rows = []
    print("MODEL COMPARISON (predicting log price)")
    # fitting each model on the same split and scoring on the test set
    for name, m in models.items():
        m.fit(Xtr, ytr)
        r2_tr = r2_score(ytr, m.predict(Xtr))
        r2_te = r2_score(yte, m.predict(Xte))
        rmse_te = np.sqrt(mean_squared_error(yte, m.predict(Xte)))
        rows.append({"model": name, "train_r2": r2_tr, "test_r2": r2_te, "test_rmse": rmse_te})
        print(f"  {name:20s} train R2={r2_tr:.3f}  test R2={r2_te:.3f}  test RMSE={rmse_te:.3f}")
    pd.DataFrame(rows).to_csv(RESULTS / "model_comparison.csv", index=False)

    # adding one block at a time and watching brand jump the R2
    brand = pd.get_dummies(df["brand_name"], drop_first=True).astype(float).values
    size = df["log_size"].values.reshape(-1, 1)
    ing = df[ing_cols].values.astype(float)
    cat = cats.values
    blocks = {"Category": cat,
              "+ Size": np.column_stack([cat, size]),
              "+ Ingredients": np.column_stack([cat, size, ing]),
              "+ Brand": np.column_stack([cat, size, ing, brand])}
    ladder = []
    print("\nBRAND LADDER (test R2 for log price)")
    # using ridge here, plain OLS blows up on the sparse collinear brand dummies
    for name, block in blocks.items():
        xtr, xte, ytr2, yte2 = train_test_split(block, y, test_size=0.2, random_state=SEED)
        m = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(xtr, ytr2)
        r2_te = r2_score(yte2, m.predict(xte))
        ladder.append({"rung": name, "n_features": block.shape[1], "test_r2": r2_te})
        print(f"  {name:16s} ({block.shape[1]:4d} features)  test R2={r2_te:.3f}")
    pd.DataFrame(ladder).to_csv(RESULTS / "brand_ladder.csv", index=False)


if __name__ == "__main__":
    main()