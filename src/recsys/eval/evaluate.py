import pandas as pd
import numpy as np
from recsys.eval.metrics import recall_at_k, ndcg_at_k

def evaluate(model, target: pd.DataFrame, k=10):
    recalls, ndcgs = [], []
    for u, true_item in zip(target.user_id, target.item_id):
        ranked = model.recommend(u, k=k)
        recalls.append(recall_at_k(ranked, true_item, k))
        ndcgs.append(ndcg_at_k(ranked, true_item, k))
    return np.mean(recalls), np.mean(ndcgs)