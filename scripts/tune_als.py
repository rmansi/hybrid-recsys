import itertools
import pandas as pd
from recsys.data.split import leave_last_out
from recsys.models.als import ALS
from recsys.eval.evaluate import evaluate

f = pd.read_parquet("data/processed/ml100k_5core.parquet")
train, valid, test = leave_last_out(f)

rows = []
for factors, reg in itertools.product([8, 16, 32, 64], [0.01, 0.05, 0.1]):
    model = ALS(factors=factors, regularization=reg).fit(train)
    recall, ndcg = evaluate(model, valid)
    rows.append({"factors": factors, "regularization": reg,
                 "recall@10": recall, "ndcg@10": ndcg})

results = pd.DataFrame(rows).sort_values("recall@10", ascending=False)
print(results.to_string(index=False))