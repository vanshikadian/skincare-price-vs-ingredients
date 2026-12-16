# 11 - running PCA on the ingredient matrix
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

SEED = 810

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def main():
    """running pca and checking a few components against all ingredients"""
    df = pd.read_csv(PROC / "products_clean.csv")
    mat = pd.read_csv(PROC / "ingredient_matrix.csv")
    df = df.merge(mat, on="product_id").dropna(subset=["log_price"]).reset_index(drop=True)
    ing_cols = [c for c in mat.columns if c != "product_id"]
    X = df[ing_cols].values.astype(float)

    pca = PCA(random_state=SEED).fit(X)
    var = pca.explained_variance_ratio_
    cum = np.cumsum(var)
    n80 = int(np.argmax(cum >= 0.80) + 1)
    n90 = int(np.argmax(cum >= 0.90) + 1)
    print("PCA on the ingredient matrix")
    print(f"  PC1 holds {var[0]:.1%}, top 5 hold {cum[4]:.1%}")
    print(f"  {n80} components reach 80%, {n90} reach 90% (out of {len(var)})")
    pd.DataFrame({"component": np.arange(1, len(var) + 1),
                  "variance_ratio": var, "cumulative": cum}).to_csv(RESULTS / "pca_variance.csv", index=False)

    # checking if a few components predict price as well as all ingredients
    y = df["log_price"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    full = LinearRegression().fit(Xtr, ytr)
    print("\nPredicting log price")
    print(f"  all {len(ing_cols)} ingredients: test R2={r2_score(yte, full.predict(Xte)):.3f}")
    for k in (5, 10, 20):
        p = PCA(n_components=k, random_state=SEED).fit(Xtr)
        m = LinearRegression().fit(p.transform(Xtr), ytr)
        print(f"  top {k:2d} components:    test R2={r2_score(yte, m.predict(p.transform(Xte))):.3f}")

    # saving a scree style figure for the paper
    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, 31), cum[:30], marker="o", color="#8bc34a")
    ax.axhline(0.80, ls="--", color="gray", lw=1)
    ax.set_xlabel("number of components")
    ax.set_ylabel("cumulative variance explained")
    ax.set_title("Most ingredient variance needs many components")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_pca.png", dpi=150)
    print("\nsaved figures/fig_pca.png")


if __name__ == "__main__":
    main()
