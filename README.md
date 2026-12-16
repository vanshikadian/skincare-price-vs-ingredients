# Are you paying for ingredients or for the bottle?

STT 810 final project by Aayushi Malhotra and Vanshika Kadian.

So this project is basically about whether a pricey skincare product is actually
getting you better ingredients or whether you're just paying for the brand and
the bottle. Prices run from about 3 dollars to 449 dollars, but every product
has a legally required ingredient list, so we can actually check what the price
buys. We split the price into two parts, a formulation part that the ingredients,
size and category explain, and a premium which is everything left over like
brand, packaging and marketing. Then we check how big each part is and whether a
bigger premium actually comes with a higher rating.

## The data

We used the Sephora Products and Skincare Reviews dataset from Kaggle, which is
CC BY 4.0 and was scraped in March 2023. After cleaning it down to usable
skincare products it's about 1884 products across 132 brands.

The raw file is already in the repo at `data/raw/product_info.csv` so you can
just clone and run. If you want it from the source, it's the `product_info.csv`
file on the Kaggle page. The scripts build everything else into `data/processed/`
themselves.

## Setup

You need Python 3.10 or newer. Install the packages with:

```
pip install -r requirements.txt
```

## How to run

Just run the scripts in order from the project root. Each one reads what the
earlier ones saved, so the order matters, and 09 needs 08 to have run first.

```
python src/01_load_clean.py
python src/02_parse_ingredients.py
python src/03_describe.py
python src/04_baseline_ols.py
python src/05_pilot_pairs.py
python src/06_tier_figure.py
python src/07_describe_styled.py
python src/08_hypothesis_tests.py
python src/09_premium_bootstrap.py
python src/10_model_comparison.py
python src/11_pca.py
python src/12_brand_premium.py
python src/13_premium_by_category.py
```

The csv outputs land in `results/` and the figures land in `figures/`.

## What the scripts do

- `01` and `02` clean the raw file and turn the ingredient text into a 0/1 matrix.
- `03` describes price and rating and saves the first figures.
- `04` builds an OLS model by hand and checks it against sklearn.
- `05` counts the look alike product pairs to see if the pair test is even doable.
- `06` and `07` are just the figures restyled for the slides.
- `08` runs the tier test and the matched pair test.
- `09` builds the premium, bootstraps by brand for the confidence interval, and
  runs a Monte Carlo on the pairs.
- `10` compares OLS, ridge and gradient boosting and builds the brand ladder.
- `11` runs PCA on the ingredient matrix.
- `12` ranks the brands by their average premium.
- `13` checks if a bigger premium goes with a higher rating in each category.

## What we found

- The priciest quartile rates about 0.09 stars above the cheapest, which is small
  but real.
- But when we match up products that have almost the same ingredients, the pricier
  one doesn't actually rate any higher.
- Ingredients, size and category explain about 47% of the log price. Once we add
  brand the model jumps from about 0.34 to about 0.78, so brand is carrying most
  of the price.
- Gradient boosting did a bit better than OLS and ridge on the held out data.

So basically a lot of what you pay for is the brand and not better ingredients or
a better rating.