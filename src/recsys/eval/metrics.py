import numpy as np


def recall_at_k(ranked, true_item, k=10):
    return float(true_item in ranked[:k])


def ndcg_at_k(ranked, true_item, k=10):
    top = list(ranked[:k])
    if true_item not in top:
        return 0.0
    return 1.0 / np.log2(top.index(true_item) + 2)