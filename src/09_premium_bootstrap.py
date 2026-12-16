# 09 - building the premium, bootstrapping brands, running Monte Carlo on the pairs
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(810)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

N_BOOT = 2000
N_MC = 10000


def ols_fit(X, y):
    """fitting least squares with an intercept"""
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta


def main():
    """building the premium, bootstrapping brands and running monte carlo"""
    df = pd.read_csv(PROC / "products_clean.csv")
    mat = pd.read_csv(PROC / "ingredient_matrix.csv")
    df = df.merge(mat, on="product_id").dropna(subset=["size_oz", "log_price", "rating"]).reset_index(drop=True)

    ing_cols = [c for c in mat.columns if c != "product_id"]
    cats = pd.get_dummies(df["secondary_category"], drop_first=True).astype(float)
    X = np.column_stack([df[ing_cols].values.astype(float),
                         df["log_size"].values.reshape(-1, 1), cats.values])
    y = df["log_price"].values

    # formulation price is the fit, premium is whats left over
    beta = ols_fit(X, y)
    fitted = beta[0] + X @ beta[1:]
    premium = y - fitted
    r2 = 1 - ((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"Formulation model R2 = {r2:.3f}")

    work = pd.DataFrame({"premium": premium, "rating": df["rating"].values,
                         "brand": df["brand_name"].values})
    slope = ols_fit(work["premium"].values.reshape(-1, 1), work["rating"].values)[1]
    print(f"\nPremium vs rating slope = {slope:+.4f}")

    # bootstrapping whole brands since products from one brand are not independent
    brands = work["brand"].unique()
    by_brand = {b: work.index[work["brand"] == b].to_numpy() for b in brands}
    boot = np.empty(N_BOOT)
    for k in range(N_BOOT):
        pick = rng.choice(brands, size=len(brands), replace=True)
        idx = np.concatenate([by_brand[b] for b in pick])
        s = work.loc[idx]
        boot[k] = ols_fit(s["premium"].values.reshape(-1, 1), s["rating"].values)[1]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  95% CI by brand bootstrap ({lo:+.4f}, {hi:+.4f})")
    pd.DataFrame([{"premium_rating_slope": slope, "ci_low": lo, "ci_high": hi,
                   "formulation_r2": r2, "n": len(df)}]).to_csv(RESULTS / "premium_rating.csv", index=False)

    # running a Monte Carlo null on the pairs by flipping which one is expensive
    pairs = pd.read_csv(RESULTS / "matched_pairs.csv")
    d = (pairs["rating_expensive"] - pairs["rating_cheap"]).dropna().values
    obs = d.mean()
    flips = rng.choice([1, -1], size=(N_MC, len(d)))
    null_means = (flips * np.abs(d)).mean(axis=1)
    p_mc = (np.abs(null_means) >= abs(obs)).mean()
    print(f"\nMonte Carlo on {len(d)} pairs: observed gap={obs:+.3f}, p={p_mc:.3f}")
    pd.DataFrame([{"observed_gap": obs, "p_value": p_mc, "n_pairs": len(d), "n_draws": N_MC}]
                 ).to_csv(RESULTS / "montecarlo_pairs.csv", index=False)


if __name__ == "__main__":
    main()
