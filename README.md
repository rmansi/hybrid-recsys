# Hybrid Recommender System

[![Tests](https://github.com/rmansi/hybrid-recsys/actions/workflows/tests.yml/badge.svg)](https://github.com/rmansi/hybrid-recsys/actions/workflows/tests.yml)

**[Try the live demo](https://hybrid-recommedation-sys.streamlit.app/)** (it sleeps when nobody is using it, so the first visit can take a minute)

## Summary

A recommender for Amazon Cell Phones & Accessories (2,752,785 interactions, 380,999 users, 111,480 items after a 5-core filter). Each model predicts the next 10 items per user from implicit feedback, evaluated with a time-based leave-last-out split. MovieLens-100K was used to develop the methods.

**Test results, warm items (Recall@10 / NDCG@10):**

| Model | Recall@10 / NDCG@10 |
|---|---|
| Popularity | 0.0094 / 0.0047 |
| Two-tower (mean of 3 seeds) | 0.0103 / 0.0053 |
| ALS (256 factors) | 0.0198 / 0.0108 |
| ALS + two-tower blend | 0.0202 / 0.0110 |

- **ALS is the strongest model on warm items**, at about twice popularity. Blending in the two-tower only ties it (0.0385 vs 0.0380 on validation, within noise).
- **Only the two-tower can score new products.** On items never seen in training it reaches cold test Recall@10 of 0.0180. Popularity and ALS cannot score them at all.
- **The cold-start trade-off:** reserving one of the 10 slots for a new product gives cold test Recall@10 of 0.0035 and costs about 6% of warm recall (0.0202 to 0.0190). The hybrid's value is that new products can be recommended at all, not better overall accuracy. On a pooled metric over all targets it is slightly worse than ignoring cold items.
- **Where it fails:** about 38% of validation targets are items with fewer than 20 training interactions, and every model scores close to zero on them. Recommendations skew far more popular than what users actually bought next.
- **Absolute numbers are low** (Recall@10 around 0.02 on test), and all models drop sharply from validation to test, for a reason I did not investigate. See Limits for what was and was not tested.

A Streamlit demo is described under [Demo](#demo).

## Problem

Online stores have about 10 recommendation slots per visit. Poor lists lose sales, and new products rarely get seen. This project predicts the 10 items a user is most likely to interact with next, using implicit feedback (who rated what, ignoring star ratings). Evaluation holds out each user's most recent interaction.

## Status

- **Built:** a data filter (5-core), a time-based leave-last-out split with a leakage test, Recall@10 and NDCG@10 with hand-computed tests, popularity, item-kNN, ALS, MF-BPR (PyTorch), and a two-tower model with content features and a popularity correction. A hybrid of ALS and the two-tower, and an error analysis, are on the larger dataset.
- **Datasets:** MovieLens-100K (small, used to develop the methods) and Amazon Reviews 2023, Cell Phones & Accessories (2.75 million interactions, used for the main results).
- **Not done:** item-kNN on the Amazon data and several random cold-item sets.
## Results (MovieLens-100K)

### Validation (3 time-based folds, used to choose settings)

| Model | Recall@10 (mean ± std) | NDCG@10 (mean) |
| --- | --- | --- |
| Popularity | 0.0686 ± 0.0010 | 0.0328 |
| Item-kNN | 0.1244 ± 0.0043 | 0.0610 |
| ALS, 16 factors, reg 0.05 | 0.1368 ± 0.0038 | 0.0685 |
| ALS, 32 factors, reg 0.05 | 0.1531 ± 0.0035 | 0.0759 |
| ALS, 64 factors, reg 0.05 | 0.1502 ± 0.0101 | 0.0746 |
| MF-BPR (lr 0.01, wd 1e-5) | 0.1361 ± 0.0020 | 0.0646 |

The highest mean in the fold grid was ALS with 32 factors and regularization 0.1 (Recall@10 0.1545 ± 0.0030). We kept regularization 0.05 for the test run. Regularization 0.1 scored slightly higher on validation (0.1545 vs. 0.1531), and we did not compare the two settings further before testing.

### Test (models refit on train + validation, scored once)

| Model | Recall@10 | NDCG@10 |
| --- | --- | --- |
| Popularity | 0.0870 | 0.0452 |
| Item-kNN | 0.1103 | 0.0572 |
| ALS, default (64 factors, reg 0.05) | 0.1432 | 0.0714 |
| ALS, tuned (32 factors, reg 0.05) | 0.1421 | 0.0764 |
| MF-BPR (lr 0.01, wd 1e-5) | 0.1315 | 0.0666 |

On validation, ALS with 32 factors scored higher than the default. On test, the tuned and default ALS are nearly equal in Recall@10 (0.1421 vs. 0.1432), and the tuned version has higher NDCG@10 (0.0764 vs. 0.0714).

## Data and split

- **Dataset:** MovieLens-100K, with 100,000 ratings from 943 users on 1,682 movies. Timestamps run from September 1997 to April 1998.
- **Filter:** a 5-core filter repeatedly removes users and items with fewer than 5 interactions. The result has 99,287 ratings, 943 users, and 1,349 items.
- **Split:** leave-last-out by time. Each user's newest rating is the test item, the second newest is validation, and the rest is training.
- **Leakage check:** a test confirms that no training rating is newer than the user's test rating.
- **Ties:** about 50,000 ratings share a user and timestamp with another rating. Ties are broken by item ID.
- **Evaluation:** each model ranks the full catalog, excluding items the user rated in the training data. The two-tower warm results rank warm items only (cold items are excluded). The cold results rank all items.

## Matrix factorization with BPR (PyTorch)

Each user and each item gets a learned vector, and a user's score for an item is the dot product of their two vectors. BPR trains on triples: a user, one item they rated (a positive), and one item they did not rate (a negative). The loss pushes the positive's score above the negative's.

Negatives are sampled uniformly from the items in the training data that the user has not rated in training. Validation and test items are never used as negatives, so the model is not trained to push down the items it will be tested on. New negatives are drawn every epoch.

Settings: 64-dimensional vectors, Adam optimizer, batch size 2048, 20 epochs, seed 42. Learning rate and weight decay were searched over a small grid (learning rates from 1e-3 to 3e-2, weight decay from 0 to 1e-3) on the same three validation folds used for the baselines. The best setting was learning rate 0.01 with weight decay 1e-5. The per-fold check against the runner-up (weight decay 1e-6) showed the chosen setting ahead in two of three folds, with the largest margin in the third. The test set was scored once, after refitting on train plus validation.

Training length was fixed at 20 epochs rather than chosen by the best epoch. In a single-split run, validation Recall@10 moved between about 0.08 and 0.14 from epoch to epoch, so picking the best epoch would have been selection on noise.

Results: validation Recall@10 0.1361 ± 0.0020 (folds 0.1347, 0.1347, 0.1389); test Recall@10 0.1315, NDCG@10 0.0666.

MF-BPR beats item-kNN and popularity on test but trails ALS. One possible explanation is that ALS handles sparse implicit feedback well, but we have not tested this. Another is that the MF settings were tuned on a smaller search than ALS's, which also remains untested.

## Two-tower model (MovieLens-100K)

Each movie is represented by a learned ID vector, its 19 genre flags, and an embedding of its title (`all-MiniLM-L6-v2`, 384 dimensions). Each user is represented by a learned ID vector and the average genre profile of their training history. Training uses the other users' movies in each batch as negatives. Twenty percent of positive item IDs are replaced by an "unknown item" row during training, so that row learns a usable vector for cold items.

The popularity correction subtracts each item's log sampling frequency from the training scores, so popular movies are not pushed down as negatives.

The title model was chosen on validation after the model without titles. Its test results are reported below, alongside the earlier model's.

**Validation (warm items, model seed 42):**

| Model | Recall@10 | NDCG@10 |
| --- | --- | --- |
| Two-tower, no correction, no titles (dropout 0.2) | 0.0613 | 0.0286 |
| Two-tower, correction, no titles | 0.1377 | 0.0660 |
| Two-tower, correction, titles (chosen model) | 0.1528 | 0.0748 |
| Popularity | 0.0799 | 0.0387 |

Without titles, validation Recall@10 ranged from 0.1285 to 0.1377 across model seeds 42, 7, and 123. The title model was run with seed 42 only. The data split was fixed for all runs.

**Test (warm items, scored once per model):**

| Model | Recall@10 | NDCG@10 |
| --- | --- | --- |
| Two-tower, correction, no titles | 0.1503 | 0.0747 |
| Two-tower, correction, titles (chosen model) | 0.1349 | 0.0655 |
| Popularity | 0.0840 | 0.0405 |

The title model scored lower than the model without titles on the warm test set, even though it scored higher on validation. The gap is about 1.3 standard errors for 845 users, so it may be noise. We did not select between the two models using the test set. Both models still beat popularity on test.

The two-tower models were trained on the training split only. The ALS and MF rows in the table above were refit on training plus validation before testing, so the two-tower rows are not directly comparable to them.

**Cold start (held-out movies, not reliable yet):**

Cold items were 135 movies with all their ratings held out of training. For the title model, validation had 79 cold interactions with Recall@10 0.0380 (3 hits), and test had 98 users with Recall@10 0.0816 (8 hits) and NDCG@10 0.0541. The model without titles scored 0.0714 on test (7 hits). A random list would score about 0.008 (our estimate). The counts are small, so the cold-start result is suggestive, not conclusive.

## Amazon Reviews 2023: Cell Phones & Accessories

### Data and split

- **Dataset:** Amazon Reviews 2023, Cell Phones & Accessories, with item metadata. 20,812,945 raw reviews; 20,560,480 after keeping each user's earliest review of each item.
- **Filter:** an iterative 5-core filter leaves 2,752,785 interactions, 380,999 users, and 111,480 items. Every item has metadata.
- **Split:** leave-last-out by time, as for MovieLens. Each user's newest interaction is test, the second newest is validation.
- **Cold items:** 10% of items (11,148, random, seed 42) are removed from training entirely. Evaluation is split into warm targets (the held-out item was seen in training) and cold targets (it was not).

| | Warm train | Warm valid | Warm test | Cold valid | Cold test |
|---|---|---|---|---|---|
| Interactions | 1,790,125 | 341,710 | 341,874 | 39,289 | 39,125 |

- **Evaluation:** each model ranks the catalog and excludes the user's training items. Warm results rank warm items only (cold items are removed from the candidates, which a deployed system could not do). Cold results rank every item.

### Two-tower model

Each product gets a learned ID vector, 51 sub-category flags (the 50 most common plus "other"), and a text embedding (`all-MiniLM-L6-v2`, 384 dimensions) of "title | store | features | description" (cut at 1,500 characters). Each user gets a learned ID vector and the average sub-category profile of their training history. Both towers end in an MLP and a unit-length 64-dimensional vector; the score is a dot product. Training uses an in-batch softmax (temperature 0.05, batch 1024, learning rate 3e-3, 30 epochs) with duplicate-item masking and a log-frequency popularity correction. A fraction of training item IDs is replaced by a shared "unknown" ID, so that vector, plus the features, is what cold items are scored with.

**ID dropout trade-off** (validation, seed 42, fraction of IDs replaced):

| Item representation | ID dropout | Warm R@10 / NDCG | Cold R@10 / NDCG |
|---|---|---|---|
| Title embedding only | 0.2 | 0.0162 / 0.0085 | 0.0029 / 0.0011 |
| Title + store + features + description | 0.2 | 0.0157 / 0.0081 | 0.0064 / 0.0031 |
| Same text | 0.4 | 0.0163 / 0.0085 | 0.0127 / 0.0064 |
| Same text | 0.6 | 0.0151 / 0.0079 | 0.0269 / 0.0153 |
| Same text | 0.8 | 0.0152 / 0.0079 | 0.0319 / 0.0164 |
| Popularity | | 0.0122 / 0.0062 | n/a |

Dropout 0.8 was chosen by a rule written down after the 0.2 to 0.6 runs and before the 0.8 run: highest cold recall with warm Recall@10 at least 20% above popularity. Over three model seeds (42, 7, 123) at dropout 0.8, validation warm Recall@10 is 0.0151 ± 0.0003 and cold Recall@10 is 0.0265 ± 0.0048. The two-tower beats popularity on warm items by 24% on validation and by 10% on test (0.0103 vs 0.0094).

Test results for the chosen setting, each seed scored once:

| Seed | Warm R@10 / NDCG | Cold R@10 / NDCG |
|---|---|---|
| 42 | 0.0104 / 0.0053 | 0.0208 / 0.0108 |
| 7 | 0.0105 / 0.0054 | 0.0153 / 0.0072 |
| 123 | 0.0101 / 0.0053 | 0.0178 / 0.0092 |

Means: warm 0.0103 ± 0.0002, cold 0.0180 ± 0.0028 (NDCG 0.0091 ± 0.0018).

### All models on Cell Phones & Accessories

Same split for every model: 10% of items held out entirely (seed 42), time-based leave-last-out, Recall@10 and NDCG@10 over the catalog, training items excluded. "Warm" excludes cold items from the candidates. Popularity and ALS cannot score items they never saw in training, so their cold result is not available.

| Model | Warm valid R@10 / NDCG | Warm test R@10 / NDCG | Cold test R@10 / NDCG |
|---|---|---|---|
| Popularity | 0.0122 / 0.0062 | 0.0094 / 0.0047 | n/a |
| Two-tower (mean of 3 seeds) | 0.0151 / 0.0079 | 0.0103 / 0.0053 | 0.0180 / 0.0091 |
| ALS (256 factors) | 0.0380 / 0.0213 | 0.0198 / 0.0108 | n/a |
| ALS + two-tower blend (w = 0.5) | 0.0385 / 0.0215 | 0.0202 / 0.0110 | n/a |

ALS is clearly the strongest model on warm items. The two-tower is the only model here that can score items it has never seen.

**ALS tuning** (validation only, 15 iterations, warm Recall@10 / NDCG@10):

| factors | reg | alpha | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| 64 | 0.1 | 1 | 0.0156 | 0.0093 |
| 64 | 0.01 | 1 | 0.0155 | 0.0092 |
| 64 | 1.0 | 1 | 0.0156 | 0.0093 |
| 64 | 100 | 1 | 0.0100 | 0.0053 |
| 64 | 0.1 | 10 | 0.0269 | 0.0154 |
| 64 | 0.1 | 40 | 0.0307 | 0.0171 |
| 64 | 0.1 | 100 | 0.0316 | 0.0175 |
| 128 | 0.1 | 100 | 0.0357 | 0.0199 |
| 256 | 0.1 | 100 | 0.0380 | 0.0213 |

Alpha (beyond 10) and factors (beyond 64) were extended after seeing the trend, not fixed in advance. 512 factors was not tried. Regularization between 0.01 and 1.0 made no visible difference.

**Hybrid.** Warm items are scored by a 50/50 blend of per-user standardized ALS and two-tower scores. The blend is a tie with ALS alone on warm items (0.0385 vs 0.0380 on validation, within the noise of about 0.0003). Cold items can only come from the two-tower, so they are given reserved slots in the top 10:

| Cold slots (k) | Valid cold R@10 | Valid warm R@10 | Test cold R@10 | Test warm R@10 |
|---|---|---|---|---|
| 0 | 0.0000 | 0.0385 | 0.0000 | 0.0202 |
| 1 | 0.0050 | 0.0365 | 0.0035 | 0.0190 |
| 2 | 0.0100 | 0.0342 | | |
| 3 | 0.0139 | 0.0317 | | |

k = 1 was chosen by a rule fixed before running: highest cold recall with warm recall at least 90% of the k = 0 value. An additive score offset for cold items traced about the same trade-off. On a pooled metric over both kinds of targets, the hybrid is not better than ignoring cold items, since only about 10% of events here are cold. Its value is that new products can be recommended at all, at a cost of about 6% warm recall at k = 1 on test.

### Error analysis (validation, warm targets)

- Recall falls as a user's training history grows: ALS 0.0431 for 3 or fewer items, 0.0114 for 20 or more. The cause was not tested.
- About 38% of targets are items with fewer than 20 training interactions. All three models score close to zero on them. About 81% of ALS's hits come from the 29% of targets with 100 or more training interactions.
- The two-tower is competitive only on the most popular targets (500+ interactions: 0.1440 vs ALS 0.1583) and far behind elsewhere (100-499: 0.0163 vs 0.0883).
- Recommendations are much more popular than the targets (median training count of targets 34; of ALS recommendations 300; of two-tower recommendations 687). Catalog coverage of warm items: ALS 11.7%, two-tower 6.4%.

## Demo

A Streamlit app (`demo/app.py`, [live here](https://hybrid-recommedation-sys.streamlit.app/)) shows the hybrid model's top 10 next to ALS's top 10 for 200 sampled validation users, along with each user's recent purchases and the held-out purchase. The recommendations were computed ahead of time by `scripts/build_demo_data.py` and saved in `demo/demo_data.json`, so the app needs no models or data download. Run it with `pip install -r demo/requirements.txt` and `streamlit run demo/app.py`.

![A user whose held-out purchase appears in both lists](docs/demo_hit.png)

![A user whose held-out purchase appears in neither list](docs/demo_miss.png)

I picked these two examples by browsing the 200 demo users, one hit and one miss. Across all 200 users, the held-out purchase was in the hybrid top 10 for 4 users and in the ALS top 10 for 6 (validation split), so the miss is the typical case.

## Data and attribution

This project uses the Amazon Reviews 2023 dataset (Cell Phones and Accessories category) from the McAuley Lab:

- Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, arXiv:2403.03952 (2024). https://arxiv.org/abs/2403.03952
- Dataset: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

The dataset card does not state a license. The maintainers say the data is made available primarily for research purposes, so I use it only for this learning and portfolio project. The repository contains no raw or processed data and no model files. The one exception is `demo/demo_data.json`, which holds product titles, categories and ASINs for the 200 demo users' purchases and recommendations, with users shown only as "User N". The "How to run" section shows how to download the data. The demo shows those product titles, and users appear only as "User N" labels.

## Limits

- **MovieLens sample size:** 943 users.
- **Dataset:** MovieLens is a movie-rating dataset, not e-commerce purchases.
- **Filter order:** the 5-core filter runs on all the data before the split, so it sees interactions that later become test items.
- **Ties:** same-second ratings are ordered by item ID, which is a convention rather than real order.
- **Cold start:** suggestive, not conclusive. The title model had 3 hits on 79 validation interactions and 8 hits on 98 test users. The 135 held-out movies are a small sample.
- **MovieLens test set:** the MovieLens test set has been scored for two two-tower models (with and without titles). Results on it are no longer a fresh estimate for either model.
- **Cell Phones, cold items:** one random 10% draw (seed 42), so the cold results depend on that draw.
- **Cell Phones, baselines:** item-kNN was not run at this size. ALS used 15 iterations.
- **Warm evaluation** removes cold items from the candidates, which a real system could not do. The mixed-catalog runs in the hybrid section are the stricter view.
- **Cell Phones, test use:** the test set was scored for popularity, the two-tower (three seeds), ALS at 64 factors (by mistake, 0.0170 / 0.0093) and at 256 factors (final), and the hybrid at k = 0 and k = 1.
- **Validation to test drop:** all models drop sharply from validation to test (for example ALS 0.0380 to 0.0198). The cause was not investigated.
- **Hybrid:** uses two-tower seed 42 only.
- **Error analysis:** descriptive, run on validation, and not broken down by product category.

## How to run

```bash
pip install -e .
pytest -q
```

**MovieLens-100K**

```bash
python scripts/tune_als.py                # validation grid for ALS
python scripts/multifold_validate.py      # 3-fold validation for all models
python scripts/final_test.py              # test set, run once
python scripts/train_two_tower.py         # two-tower and popularity, validation
python scripts/train_two_tower.py --test  # also scores test; run once, final settings only
```

The scripts read `data/processed/ml100k_5core.parquet`, which is the output of the 5-core filter. The MF-BPR tuning grid, per-fold check, and final test run are in `notebooks/1.data_processing.ipynb`.

**Amazon Cell Phones & Accessories**

Downloads (about 8.7 GB of reviews and 3.7 GB of metadata):

```bash
mkdir -p data/raw/amazon
curl -L -o data/raw/amazon/Cell_Phones_and_Accessories.jsonl "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Cell_Phones_and_Accessories.jsonl"
curl -L -o data/raw/amazon/meta_Cell_Phones_and_Accessories.jsonl "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_Cell_Phones_and_Accessories.jsonl"
```

Then:

```bash
python scripts/measure_category.py                       # dedupe, 5-core, ID maps
python scripts/build_item_features.py                    # sub-category flags
python scripts/build_item_text.py                        # text embeddings (48 min in our run)
python scripts/train_cell_phones.py --save               # two-tower, validation, saves vectors
python scripts/als_cell_phones.py --factors 256 --alpha 100 --save
python scripts/hybrid_cell_phones.py --slots             # hybrid, validation
python scripts/error_analysis.py                         # about 36 min in our run
python scripts/build_item_titles.py                      # item titles for the demo
python scripts/build_demo_data.py                        # 200-user demo data (not committed)
pip install streamlit && streamlit run demo/app.py       # demo app
```

Test is scored by adding `--test` to the training, ALS and hybrid scripts, once, for final settings only. For ALS that is `python scripts/als_cell_phones.py --factors 256 --alpha 100 --test`; for the hybrid it is `python scripts/hybrid_cell_phones.py --slots --test`.
