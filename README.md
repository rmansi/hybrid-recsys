# Hybrid Recommender System (in progress)

## Problem

Online stores have about 10 recommendation slots per visit. Poor lists lose sales, and new products rarely get seen. This project predicts the 10 items a user is most likely to interact with next, using implicit feedback (who rated what, ignoring star ratings). Evaluation holds out each user's most recent interaction.

## Status

- **Built:** a data filter (5-core), a time-based leave-last-out split with a leakage test, Recall@10 and NDCG@10 functions with hand-computed tests, popularity, item-kNN, and ALS baselines, and multi-fold validation.
- **Planned:** matrix factorization with BPR in PyTorch, a two-tower model for cold-start items, and the Amazon Reviews 2023 (Video_Games) dataset.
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

The highest mean in the fold grid was ALS with 32 factors and regularization 0.1 (Recall@10 0.1545 ± 0.0030). We kept regularization 0.05 because it was the setting scored on the test set.

### Test (models refit on train + validation, scored once)

| Model | Recall@10 | NDCG@10 |
| --- | --- | --- |
| Popularity | 0.0870 | 0.0452 |
| Item-kNN | 0.1103 | 0.0572 |
| ALS, default (64 factors, reg 0.05) | 0.1432 | 0.0714 |
| ALS, tuned (32 factors, reg 0.05) | 0.1421 | 0.0764 |

On validation, ALS with 32 factors scored higher than the default. On test, the tuned and default ALS are nearly equal in Recall@10 (0.1421 vs. 0.1432), and the tuned version has higher NDCG@10 (0.0764 vs. 0.0714).

## Data and split

- **Dataset:** MovieLens-100K, with 100,000 ratings from 943 users on 1,682 movies. Timestamps run from September 1997 to April 1998.
- **Filter:** a 5-core filter repeatedly removes users and items with fewer than 5 interactions. The result has 99,287 ratings, 943 users, and 1,349 items.
- **Split:** leave-last-out by time. Each user's newest rating is the test item, the second newest is validation, and the rest is training.
- **Leakage check:** a test confirms that no training rating is newer than the user's test rating.
- **Ties:** about 50,000 ratings share a user and timestamp with another rating. Ties are broken by item ID.
- **Evaluation:** each model ranks the full catalog, excluding items the user rated in the training data.

## Limits

- **Sample size:** 943 users.
- **Dataset:** MovieLens is a movie-rating dataset, not e-commerce purchases.
- **Filter order:** the 5-core filter runs on all the data before the split, so it sees interactions that later become test items.
- **Ties:** same-second ratings are ordered by item ID, which is a convention rather than real order.
- **Cold start:** not evaluated yet.

## How to run

```bash
pip install -e .
pytest -q
python scripts/tune_als.py            # validation grid for ALS
python scripts/multifold_validate.py  # 3-fold validation for all models
python scripts/final_test.py          # test set, run once
```

The scripts read `data/processed/ml100k_5core.parquet`, which is the output of the 5-core filter.
