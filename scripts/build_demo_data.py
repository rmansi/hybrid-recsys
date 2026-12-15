import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from recsys.data.split import leave_last_out

SEED = 42
P = 'data/processed/'
N_DEMO = 200

# ---- data (identical to the other scripts) ----
df = pd.read_parquet(P + 'cell_phones_5core.parquet')
item_ids = np.load(P + 'cell_phones_item_ids.npy')
user_ids = np.sort(df['user_id'].unique())
N, U = len(item_ids), len(user_ids)
df['item_pos'] = pd.Series(np.arange(N), index=item_ids).loc[df['item_id'].values].values
df['user_pos'] = pd.Series(np.arange(U), index=user_ids).loc[df['user_id'].values].values

rng = np.random.default_rng(SEED)
cold_pos = rng.choice(N, size=int(round(0.10 * N)), replace=False)
is_cold = np.zeros(N, dtype=bool)
is_cold[cold_pos] = True

train, valid, test = leave_last_out(df)
def warm(d): return d[~is_cold[d['item_pos'].values]]
warm_train, warm_valid = warm(train), warm(valid)

warm_positions = np.where(~is_cold)[0]
W = len(warm_positions)
id_index = np.full(N, W, dtype=np.int64)
id_index[warm_positions] = np.arange(W)
M = csr_matrix((np.ones(len(warm_train), dtype=np.float32),
                (warm_train['user_pos'].values, warm_train['item_pos'].values)), shape=(U, N))
ucnt = np.asarray(M.sum(axis=1)).ravel()

assert (np.load(P + 'warm_positions.npy') == warm_positions).all()
UA = torch.from_numpy(np.load(P + 'als_user_f256_a100.npy'))
IA = torch.from_numpy(np.load(P + 'als_item_f256_a100.npy')).T.contiguous()
UT = torch.from_numpy(np.load(P + 'tt_user_vecs_seed42.npy'))
TT_ITEMS = torch.from_numpy(np.load(P + 'tt_item_vecs_seed42.npy'))
IT = TT_ITEMS[torch.as_tensor(warm_positions)].T.contiguous()
ITc = TT_ITEMS[torch.as_tensor(cold_pos)].T.contiguous()

titles = pd.read_parquet(P + 'cell_phones_titles.parquet')
assert (titles['item_pos'].values == np.arange(N)).all()
T, C, A = titles['title'].tolist(), titles['subcat'].tolist(), titles['parent_asin'].tolist()
def item(p):
    p = int(p)
    return {'title': T[p] or '(no title)', 'category': C[p], 'asin': A[p]}

def z(S):
    return (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-8)

# ---- pick demo users: random, with a warm validation target and 5+ warm training items ----
target = dict(zip(warm_valid['user_pos'].values, warm_valid['item_pos'].values))
eligible = np.array([u for u in target if ucnt[u] >= 5])
demo = np.random.default_rng(0).choice(eligible, size=N_DEMO, replace=False)

# ---- recommendations ----
ut = torch.as_tensor(demo)
zA = z(UA[ut] @ IA)
zT = z(UT[ut] @ IT)
blend = 0.5 * zA + 0.5 * zT
for r, u in enumerate(demo):
    seen = torch.as_tensor(id_index[M.indices[M.indptr[u]:M.indptr[u + 1]]])
    zA[r, seen] = -float('inf')
    blend[r, seen] = -float('inf')
als_top = warm_positions[torch.topk(zA, 10, dim=1).indices.numpy()]
hyb_warm = warm_positions[torch.topk(blend, 9, dim=1).indices.numpy()]
hyb_cold = cold_pos[torch.topk(UT[ut] @ ITc, 1, dim=1).indices.numpy()]
hyb_top = np.concatenate([hyb_warm, hyb_cold], axis=1)

# ---- purchase history (warm training items, oldest to newest) ----
hist = warm_train[warm_train['user_pos'].isin(demo)]
if 'timestamp' in hist.columns:
    hist = hist.sort_values('timestamp')
hist_by_user = hist.groupby('user_pos')['item_pos'].apply(list).to_dict()

users, als_hits, hyb_hits = [], 0, 0
for r, u in enumerate(demo):
    t = int(target[u])
    als_hits += t in als_top[r]
    hyb_hits += t in hyb_top[r]
    users.append({
        'name': f'User {r + 1}',
        'history': [item(p) for p in hist_by_user[u][-8:]],
        'history_size': int(ucnt[u]),
        'next_item': item(t),
        'als': [dict(item(p), hit=bool(p == t)) for p in als_top[r]],
        'hybrid': [dict(item(p), hit=bool(p == t), cold=bool(i == 9))
                   for i, p in enumerate(hyb_top[r])],
    })

out = {'n_users': N_DEMO, 'als_hits': int(als_hits), 'hybrid_hits': int(hyb_hits), 'users': users}
os.makedirs('demo', exist_ok=True)
with open('demo/demo_data.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False)
print('wrote demo/demo_data.json', round(os.path.getsize('demo/demo_data.json') / 1024), 'KB')
print('ALS hits in sample:', als_hits, 'of', N_DEMO, '| hybrid hits:', hyb_hits, 'of', N_DEMO)