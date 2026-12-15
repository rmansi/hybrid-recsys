import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy.sparse import csr_matrix
from recsys.data.split import leave_last_out

SEED = 42
P = 'data/processed/'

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
cnt = np.asarray(M.sum(axis=0)).ravel()      # training count per item
ucnt = np.asarray(M.sum(axis=1)).ravel()     # training history length per user

UA = torch.from_numpy(np.load(P + 'als_user_f256_a100.npy'))
IA = torch.from_numpy(np.load(P + 'als_item_f256_a100.npy')).T.contiguous()
UT = torch.from_numpy(np.load(P + 'tt_user_vecs_seed42.npy'))
IT = torch.from_numpy(np.load(P + 'tt_item_vecs_seed42.npy'))[torch.as_tensor(warm_positions)].T.contiguous()

def z(S):
    return (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-8)

# ---- top-10 per model, warm validation targets ----
d = warm_valid
users, trues = d['user_pos'].values, d['item_pos'].values
tw = id_index[trues]
names = ['ALS', 'two-tower', 'blend']
tops = {m: np.zeros((len(d), 10), dtype=np.int64) for m in names}
chunk = 256
for s0 in tqdm(range(0, len(users), chunk), desc='scoring'):
    us = users[s0:s0 + chunk]
    ut = torch.as_tensor(us)
    zA, zT = z(UA[ut] @ IA), z(UT[ut] @ IT)
    mask = torch.zeros_like(zA, dtype=torch.bool)
    for r, u in enumerate(us):
        mask[r, torch.as_tensor(id_index[M.indices[M.indptr[u]:M.indptr[u + 1]]])] = True
    for name, S in [('ALS', zA), ('two-tower', zT), ('blend', 0.5 * zA + 0.5 * zT)]:
        S = S.clone()
        S[mask] = -float('inf')
        tops[name][s0:s0 + chunk] = torch.topk(S, 10, dim=1).indices.numpy()

res = pd.DataFrame({'hist': ucnt[users], 'pop': cnt[trues]})
for name in names:
    res[name] = (tops[name] == tw[:, None]).any(1)

def table(col, edges, labels, title):
    res['bin'] = pd.cut(res[col], edges, labels=labels)
    g = res.groupby('bin', observed=True)
    out = g[names].mean().round(4)
    out.insert(0, 'share', (g.size() / len(res)).round(3))
    out.insert(0, 'n', g.size())
    print('\n' + title)
    print(out.to_string())

print('\noverall Recall@10:', res[names].mean().round(4).to_dict())
table('hist', [-1, 3, 4, 6, 9, 19, np.inf], ['<=3', '4', '5-6', '7-9', '10-19', '20+'],
      'by user training-history length')
table('pop', [-1, 0, 4, 19, 99, 499, np.inf], ['0', '1-4', '5-19', '20-99', '100-499', '500+'],
      'by target item training count')

print('\nwhat each model recommends (top-10 over all validation users)')
print('targets: mean train count', round(cnt[trues].mean(), 1), 'median', int(np.median(cnt[trues])))
for name in names:
    recs = warm_positions[tops[name]]
    print(f'{name}: coverage {len(np.unique(recs)) / W:.4f}, '
          f'mean train count {cnt[recs].mean():.1f}, median {int(np.median(cnt[recs]))}')