"""
Checks whether a bigger premium goes with a higher rating in each category.
The average premium is zero in every category, so we compare slopes instead.
P-values use the Bonferroni method since we test several categories at once.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 810

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIG = ROOT / "figures" / "fig_premium_by_category.png"

MIN_PRODUCTS = 30
N_BOOT = 5000


def load_products():
    """Merges products with the ingredient matrix and keeps those with a size."""
    df = pd.read_csv(PROC / "products_clean.csv")
    mat = pd.read_csv(PROC / "ingredient_matrix.csv")
    df = df.merge(mat, on="product_id").dropna(subset=["log_size", "log_price", "rating"])
    return df.reset_index(drop=True), [c for c in mat.columns if c != "product_id"]


def get_premium(df, ing_cols):
    """Returns the part of log price that ingredients, size and category miss."""
    cats = pd.get_dummies(df["secondary_category"], drop_first=True).astype(float)
    X = np.column_stack([np.ones(len(df)), df[ing_cols].to_numpy(float), df["log_size"].to_numpy(), cats.to_numpy()])
    y = df["log_price"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def slope(x, y):
    """Least squares slope of y on x"""
    dx = x - x.mean()
    return (dx @ (y - y.mean())) / (dx @ dx)


def brand_bootstrap(g, rng):
    """Resamples whole brands within one category and returns the slopes."""
    x, y = g["premium"].to_numpy(), g["rating"].to_numpy()
    rows = list(g.reset_index(drop=True).groupby("brand_name").indices.values())
    out = np.empty(N_BOOT)
    for k in range(N_BOOT):
        pick = rng.integers(len(rows), size=len(rows))
        idx = np.concatenate([rows[i] for i in pick])
        out[k] = slope(x[idx], y[idx])
    return out


def make_figure(res):
    """Plotting each category's slope with its 95% interval."""
    res = res.sort_values("slope").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = [(res["p_bonferroni"] < 0.05, "#4c78a8", "Clear link after Bonferroni"),
              (res["p_bonferroni"] >= 0.05, "#8c8c8c", "No clear link")]
    for mask, color, label in groups:
        g = res[mask]
        if len(g):
            ax.errorbar(g["slope"], g.index, fmt="o", color=color, capsize=4, label=label,
                        xerr=[g["slope"] - g["ci_low"], g["ci_high"] - g["slope"]])
    ax.axvline(0, color="black", lw=1, ls="--")
    ax.set_yticks(range(len(res)), [f"{c} (n = {n})" for c, n in zip(res["category"], res["n_products"])])
    ax.set(title="Does a bigger premium go with a higher rating?",
           xlabel="Change in rating (stars) per unit of premium, 95% CI")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)


def main():
    """Test every category, adjusting the p-values, saving the table and figure."""
    rng = np.random.default_rng(SEED)
    df, ing_cols = load_products()
    premium = get_premium(df, ing_cols)
    df = df[["brand_name", "secondary_category", "rating"]].assign(premium=premium)

    rows = []
    for cat, g in df.groupby("secondary_category"):
        if len(g) < MIN_PRODUCTS:
            print(f"skipping {cat}: only {len(g)} products")
            continue
        boot = brand_bootstrap(g, rng)
        low, high = np.percentile(boot, [2.5, 97.5])
        # two-sided p is how often the bootstrap slope lands on the other side of 0
        tail = min((boot <= 0).sum(), (boot >= 0).sum())
        rows.append({"category": cat, "n_products": len(g),
                     "n_brands": g["brand_name"].nunique(),
                     "slope": slope(g["premium"].to_numpy(), g["rating"].to_numpy()),
                     "ci_low": low, "ci_high": high,
                     "p_value": min(1, 2 * (tail + 1) / (N_BOOT + 1))})

    res = pd.DataFrame(rows)
    # Bonferroni: multiply each p-value by the number of tests, capped at 1
    res["p_bonferroni"] = (res["p_value"] * len(res)).clip(upper=1)
    res = res.sort_values("slope", ascending=False)
    print(res.round(3).to_string(index=False))

    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "premium_by_category.csv", index=False)
    make_figure(res)
    print("saved", FIG)


if __name__ == "__main__":
    main()
