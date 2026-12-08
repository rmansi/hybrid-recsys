import pandas as pd
from recsys.data.split import leave_last_out
from recsys.models.popularity import Popularity
from recsys.models.itemknn import ItemKNN
from recsys.models.als import ALS
from recsys.eval.evaluate import evaluate

f = pd.read_parquet("data/processed/ml100k_5core.parquet")
train, valid, test = leave_last_out(f)
trainval = pd.concat([train, valid])

models = {
    "popularity": Popularity(),
    "itemknn": ItemKNN(),
    "als_default": ALS(),
    "als_tuned": ALS(factors=32, regularization=0.05),
}
for name, m in models.items():
    m.fit(trainval)
    recall, ndcg = evaluate(m, test)
    print(f"{name:12s} test  Recall@10={recall:.4f}  NDCG@10={ndcg:.4f}")