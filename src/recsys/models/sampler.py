import numpy as np
import pandas as pd
import torch

def make_index(all_df):
    users = np.sort(all_df.user_id.unique())
    items = np.sort(all_df.item_id.unique())
    user_idx = pd.Series(np.arange(len(users)), index=users)
    item_idx = pd.Series(np.arange(len(items)), index=items)
    return user_idx, item_idx

def sample_triples(train, user_idx, item_idx, seed=42):
    rng = np.random.default_rng(seed)
    u = user_idx.loc[train.user_id].to_numpy()
    pos = item_idx.loc[train.item_id].to_numpy()
    neg_pool = item_idx.loc[train.item_id.unique()].to_numpy()  # training items only

    seen = {}
    for uu, ii in zip(u, pos):
        seen.setdefault(uu, set()).add(ii)

    neg = np.empty_like(pos)
    for k, uu in enumerate(u):
        while True:
            j = rng.choice(neg_pool)
            if j not in seen[uu]:
                neg[k] = j
                break
    return torch.tensor(u), torch.tensor(pos), torch.tensor(neg)