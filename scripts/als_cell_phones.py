import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from recsys.data.split import leave_last_out
from recsys.eval.metrics import recall_at_k, ndcg_at_k

ap = argparse.ArgumentParser()
ap.add_argument('--factors', type=int, default=64)
ap.add_argument('--reg', type=float, default=0.1)
ap.add_argument('--alpha', type=float, default=1.0)
ap.add_argument('--iters', type=int, default=15)
ap.add_argument('--test', action='store_true')
ap.add_argument('--save', action='store_true')
a = ap.parse_args()

SEED, MODEL_SEED = 42, 42
P = 'data/processed/'

# ---- data (identical to train_cell_phones.py) ----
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
warm_train, warm_valid, warm_test = warm(train), warm(valid), warm(test)
print('warm train:', len(warm_train), 'warm valid:', len(warm_valid), 'warm test:', len(warm_test))

warm_positions = np.where(~is_cold)[0]
W = len(warm_positions)
id_index = np.full(N, W, dtype=np.int64)
id_index[warm_positions] = np.arange(W)

M = csr_matrix((np.ones(len(warm_train), dtype=np.float32),
                (warm_train['user_pos'].values, warm_train['item_pos'].values)), shape=(U, N))

# ---- ALS on warm items only ----
Mw = (M[:, warm_positions] * a.alpha).tocsr().astype(np.float32)
model = AlternatingLeastSquares(factors=a.factors, regularization=a.reg,
                                iterations=a.iters, random_state=MODEL_SEED)
t0 = time.time()
model.fit(Mw, show_progress=True)
print(f'fit time: {(time.time() - t0) / 60:.1f} min')

def to_np(x): return x.to_numpy() if hasattr(x, 'to_numpy') else np.asarray(x)
UVt = torch.from_numpy(to_np(model.user_factors).astype(np.float32))
IVt = torch.from_numpy(to_np(model.item_factors).astype(np.float32).T.copy())

if a.save:
    tag = f'f{a.factors}_a{int(a.alpha)}'
    np.save(P + f'als_user_{tag}.npy', UVt.numpy())
    np.save(P + f'als_item_{tag}.npy', IVt.numpy().T)
    np.save(P + 'warm_positions.npy', warm_positions)
    print('saved ALS factors', tag)

def score_als(d, chunk=256):
    users, trues = d['user_pos'].values, d['item_pos'].values
    rec, ndcg = 0.0, 0.0
    for s0 in tqdm(range(0, len(users), chunk), desc='scoring', leave=False):
        us, ts = users[s0:s0 + chunk], trues[s0:s0 + chunk]
        S = UVt[torch.as_tensor(us)] @ IVt
        for r, u in enumerate(us):
            seen = id_index[M.indices[M.indptr[u]:M.indptr[u + 1]]]
            S[r, torch.as_tensor(seen)] = -float('inf')
        top = warm_positions[torch.topk(S, 10, dim=1).indices.numpy()]
        for r, t in enumerate(ts):
            rec += recall_at_k(top[r].tolist(), int(t), 10)
            ndcg += ndcg_at_k(top[r].tolist(), int(t), 10)
    n = len(users)
    return round(rec / n, 4), round(ndcg / n, 4)

print(f'ALS factors={a.factors} reg={a.reg} alpha={a.alpha} iters={a.iters}')
print('--- validation (warm items) ---')
print('ALS:', score_als(warm_valid), flush=True)

if a.test:
    print('--- test (run once, final settings only) ---')
    print('ALS, warm test:', score_als(warm_test), flush=True)