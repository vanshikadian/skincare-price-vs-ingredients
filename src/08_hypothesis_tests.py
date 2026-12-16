# 08 - running the tier test and the matched pair test
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(810)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MIN_RATIO = 1.5
JACCARD = 0.5


def jaccard(a, b):
    """getting shared ingredients over total ingredients"""
    return len(a & b) / len(a | b)


def mean_ci(x, conf=0.95):
    """getting the mean and a t based confidence interval"""
    x = np.asarray(x, float)
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    h = se * stats.t.ppf(0.5 + conf / 2, n - 1)
    return x.mean(), x.mean() - h, x.mean() + h


def tier_test(df):
    """comparing ratings in the cheapest quartile vs the most expensive"""
    df = df.copy()
    df["tier"] = pd.qcut(df["price_usd"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    q1 = df.loc[df.tier == "Q1", "rating"].dropna()
    q4 = df.loc[df.tier == "Q4", "rating"].dropna()
    t = stats.ttest_ind(q1, q4, equal_var=False)
    diff = q4.mean() - q1.mean()
    se = np.sqrt(q1.var(ddof=1) / len(q1) + q4.var(ddof=1) / len(q4))
    dfree = se**4 / ((q1.var(ddof=1) / len(q1))**2 / (len(q1) - 1)
                     + (q4.var(ddof=1) / len(q4))**2 / (len(q4) - 1))
    h = se * stats.t.ppf(0.975, dfree)
    return pd.DataFrame([{
        "mean_Q1": q1.mean(), "mean_Q4": q4.mean(), "diff_Q4_minus_Q1": diff,
        "ci_low": diff - h, "ci_high": diff + h,
        "t": t.statistic, "p_value": t.pvalue, "n_Q1": len(q1), "n_Q4": len(q4),
    }])


def build_pairs(df):
    """finding look alike pairs in one category with a real price gap"""
    # collecting every candidate pair first
    cand = []
    for _, g in df.groupby("secondary_category"):
        for i, j in combinations(g.index, 2):
            pa, pb = g.at[i, "ppo"], g.at[j, "ppo"]
            if np.isnan(pa) or np.isnan(pb):
                continue
            ratio = max(pa, pb) / min(pa, pb)
            if ratio < MIN_RATIO:
                continue
            s = jaccard(g.at[i, "ing_set"], g.at[j, "ing_set"])
            if s < JACCARD:
                continue
            # putting the pricier one per ounce first
            hi, lo = (i, j) if pa >= pb else (j, i)
            cand.append({
                "id_expensive": g.at[hi, "product_id"], "id_cheap": g.at[lo, "product_id"],
                "brand_expensive": g.at[hi, "brand_name"], "brand_cheap": g.at[lo, "brand_name"],
                "rating_expensive": g.at[hi, "rating"], "rating_cheap": g.at[lo, "rating"],
                "ppo_expensive": g.at[hi, "ppo"], "ppo_cheap": g.at[lo, "ppo"],
                "jaccard": s, "price_ratio": ratio,
                "same_brand": g.at[hi, "brand_name"] == g.at[lo, "brand_name"],
            })

    # keeping the pairs independent, each product shows up once
    # going tightest match first so we keep the best look alikes
    cand.sort(key=lambda d: d["jaccard"], reverse=True)
    used = set()
    out = []
    for d in cand:
        if d["id_expensive"] in used or d["id_cheap"] in used:
            continue
        used.add(d["id_expensive"])
        used.add(d["id_cheap"])
        out.append(d)
    return pd.DataFrame(out)


def main():
    """running both tests and saving the results"""
    df = pd.read_csv(PROC / "products_clean.csv")
    lists = pd.read_csv(PROC / "ingredient_lists.csv")
    df = df.merge(lists[["product_id", "ingredient_list"]], on="product_id")
    # using price per ounce so big bottles are not treated as pricier
    df["ppo"] = df["price_usd"] / df["size_oz"]
    df["ing_set"] = df["ingredient_list"].apply(lambda s: set(str(s).split("|")))
    RESULTS.mkdir(exist_ok=True)

    tt = tier_test(df)
    tt.to_csv(RESULTS / "tier_test.csv", index=False)
    r = tt.iloc[0]
    print("TIER TEST (rating, priciest quartile minus cheapest)")
    print(f"  mean Q1={r.mean_Q1:.3f}, mean Q4={r.mean_Q4:.3f}")
    print(f"  gap={r.diff_Q4_minus_Q1:+.3f}  95% CI ({r.ci_low:+.3f}, {r.ci_high:+.3f})  p={r.p_value:.3g}")

    pairs = build_pairs(df)
    pairs.to_csv(RESULTS / "matched_pairs.csv", index=False)
    d = (pairs["rating_expensive"] - pairs["rating_cheap"]).dropna()
    print(f"\nMATCHED PAIRS: {len(pairs)} pairs, {int((~pairs.same_brand).sum())} cross brand")
    if len(d) >= 2:
        m, lo, hi = mean_ci(d)
        tp = stats.ttest_rel(pairs["rating_expensive"], pairs["rating_cheap"], nan_policy="omit")
        print(f"  mean rating gap (expensive minus cheap)={m:+.3f}  95% CI ({lo:+.3f}, {hi:+.3f})")
        print(f"  paired t p={tp.pvalue:.3g}")
        print(f"  share where the pricier one rates higher: {(d>0).mean():.1%}")


if __name__ == "__main__":
    main()