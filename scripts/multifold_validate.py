import itertools
import numpy as np
import pandas as pd
from recsys.data.split import leave_last_out, validation_folds
from recsys.models.popularity import Popularity
from recsys.models.itemknn import ItemKNN
from recsys.models.als import ALS
from recsys.eval.evaluate import evaluate

def als_factory(factors, reg):
    return lambda: ALS(factors=factors, regularization=reg)

f = pd.read_parquet("data/processed/ml100k_5core.parquet")
train, valid, test = leave_last_out(f)   # test is not used below
dev = pd.concat([train, valid])
folds = validation_folds(dev, n_folds=3)

configs = [("popularity", Popularity), ("itemknn", ItemKNN)]
configs += [(f"als f={fa} reg={rg}", als_factory(fa, rg))
            for fa, rg in itertools.product([16, 32, 64], [0.01, 0.05, 0.1])]

rows = []
for name, make in configs:
    recalls, ndcgs = [], []
    for tr, va in folds:
        model = make().fit(tr)
        r, n = evaluate(model, va)
        recalls.append(r)
        ndcgs.append(n)
    rows.append({"model": name,
                 "recall_mean": np.mean(recalls),
                 "recall_std": np.std(recalls),
                 "ndcg_mean": np.mean(ndcgs)})

results = pd.DataFrame(rows).sort_values("recall_mean", ascending=False)
print(results.to_string(index=False, float_format="%.4f"))