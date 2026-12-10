# Hybrid Recommender System (in progress)

## Problem

Online stores have about 10 recommendation slots per visit. Poor lists lose sales, and new products rarely get seen. This project predicts the 10 items a user is most likely to interact with next, using implicit feedback (who rated what, ignoring star ratings). Evaluation holds out each user's most recent interaction.

## Status

- **Built:** a data filter (5-core), a time-based leave-last-out split with a leakage test, Recall@10 and NDCG@10 functions with hand-computed tests, popularity, item-kNN, ALS, matrix factorization with BPR (PyTorch), a two-tower model with genre and title features and a popularity correction, and multi-fold validation.
- **Planned:** a more reliable cold-start evaluation (more held-out movies, several model seeds), and the Amazon Reviews 2023 (Video_Games) dataset.
- **Results below** use MovieLens-100K only.

## Results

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

## Two-tower model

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

## Limits

- **Sample size:** 943 users.
- **Dataset:** MovieLens is a movie-rating dataset, not e-commerce purchases.
- **Filter order:** the 5-core filter runs on all the data before the split, so it sees interactions that later become test items.
- **Ties:** same-second ratings are ordered by item ID, which is a convention rather than real order.
- **Cold start:** suggestive, not conclusive. The title model had 3 hits on 79 validation interactions and 8 hits on 98 test users. The 135 held-out movies are a small sample.
- **Test use:** the MovieLens test set has been scored for two two-tower models (with and without titles). Results on it are no longer a fresh estimate for either model.

## How to run

```bash
pip install -e .
pytest -q
python scripts/tune_als.py                # validation grid for ALS
python scripts/multifold_validate.py      # 3-fold validation for all models
python scripts/final_test.py              # test set, run once
python scripts/train_two_tower.py         # two-tower and popularity, validation
python scripts/train_two_tower.py --test  # also scores test; run once, final settings only
```

The MF-BPR tuning grid, per-fold check, and final test run are in `notebooks/1.data_processing.ipynb`.

The scripts read `data/processed/ml100k_5core.parquet`, which is the output of the 5-core filter.