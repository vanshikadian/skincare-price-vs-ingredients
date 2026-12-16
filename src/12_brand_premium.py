# 12 - ranking brands by how big their premium is
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

MIN_PRODUCTS = 5


def ols_fit(X, y):
    """fitting least squares with an intercept"""
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta


def main():
    """building the premium and ranking brands by their average premium"""
    df = pd.read_csv(PROC / "products_clean.csv")
    mat = pd.read_csv(PROC / "ingredient_matrix.csv")
    df = df.merge(mat, on="product_id").dropna(subset=["size_oz", "log_price"]).reset_index(drop=True)

    ing_cols = [c for c in mat.columns if c != "product_id"]
    cats = pd.get_dummies(df["secondary_category"], drop_first=True).astype(float)
    X = np.column_stack([df[ing_cols].values.astype(float),
                         df["log_size"].values.reshape(-1, 1), cats.values])
    y = df["log_price"].values

    # premium is the price left after ingredients, size and category
    beta = ols_fit(X, y)
    premium = y - (beta[0] + X @ beta[1:])
    work = pd.DataFrame({"brand_name": df["brand_name"].values, "premium": premium})

    # averaging the premium per brand, keeping brands with a few products
    g = work.groupby("brand_name")["premium"].agg(["mean", "count"])
    g = g[g["count"] >= MIN_PRODUCTS].sort_values("mean", ascending=False)
    g.columns = ["mean_premium", "n_products"]
    g.to_csv(RESULTS / "brand_premium.csv")

    print(f"ranked {len(g)} brands with at least {MIN_PRODUCTS} products")
    print("\nbiggest premium (paying most for the brand):")
    print(g.head(10).round(3).to_string())
    print("\nsmallest premium (most of the price is the formulation):")
    print(g.tail(10).round(3).to_string())

    # plotting the top and bottom brands
    top = g.head(10)
    bottom = g.tail(10)
    show = pd.concat([top, bottom])
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#c0504d" if v > 0 else "#4c78a8" for v in show["mean_premium"]]
    ax.barh(range(len(show)), show["mean_premium"], color=colors)
    ax.set_yticks(range(len(show)), show.index)
    ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=1)
    ax.set_xlabel("average premium (log price above the formulation)")
    ax.set_title("Which brands charge the most above their formulation")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig_brand_premium.png", dpi=150)
    print("\nsaved figures/fig_brand_premium.png")


if __name__ == "__main__":
    main()
