import sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy.sparse import csr_matrix
from recsys.data.split import leave_last_out
from recsys.eval.metrics import recall_at_k, ndcg_at_k

SEED = 42
P = 'data/processed/'
MIXED = '--mixed' in sys.argv
RUN_TEST = '--test' in sys.argv
SLOTS = '--slots' in sys.argv
KS = [0, 1, 2, 3]
W_BLEND = 0.5                                 # chosen on warm validation (highest Recall@10)
WS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
BS = [-1e9, 0.0, 1.0, 2.0, 3.0, 4.0]          # -1e9 means cold items are never recommended
if RUN_TEST and '--w' in sys.argv:
    WS = [float(sys.argv[sys.argv.index('--w') + 1])]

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
def cold(d): return d[is_cold[d['item_pos'].values]]
warm_train, warm_valid, warm_test = warm(train), warm(valid), warm(test)
cold_valid, cold_test = cold(valid), cold(test)

warm_positions = np.where(~is_cold)[0]
W = len(warm_positions)
id_index = np.full(N, W, dtype=np.int64)
id_index[warm_positions] = np.arange(W)
M = csr_matrix((np.ones(len(warm_train), dtype=np.float32),
                (warm_train['user_pos'].values, warm_train['item_pos'].values)), shape=(U, N))

# ---- saved model outputs ----
assert (np.load(P + 'warm_positions.npy') == warm_positions).all()
UA = torch.from_numpy(np.load(P + 'als_user_f256_a100.npy'))
IA = torch.from_numpy(np.load(P + 'als_item_f256_a100.npy')).T.contiguous()
UT = torch.from_numpy(np.load(P + 'tt_user_vecs_seed42.npy'))
TT_ITEMS = torch.from_numpy(np.load(P + 'tt_item_vecs_seed42.npy'))
IT = TT_ITEMS[torch.as_tensor(warm_positions)].T.contiguous()
ITc = TT_ITEMS[torch.as_tensor(cold_pos)].T.contiguous()
all_pos = np.concatenate([warm_positions, cold_pos])

def z(S):
    return (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-8)

def seen_warm(u):
    return torch.as_tensor(id_index[M.indices[M.indptr[u]:M.indptr[u + 1]]])

# ---- mode 1: warm items only, sweep the blend weight w ----
def score_blend(d, chunk=256):
    users, trues = d['user_pos'].values, d['item_pos'].values
    rec = {w: 0.0 for w in WS}
    ndcg = {w: 0.0 for w in WS}
    for s0 in tqdm(range(0, len(users), chunk), desc='scoring', leave=False):
        us, ts = users[s0:s0 + chunk], trues[s0:s0 + chunk]
        ut = torch.as_tensor(us)
        zA, zT = z(UA[ut] @ IA), z(UT[ut] @ IT)
        mask = torch.zeros_like(zA, dtype=torch.bool)
        for r, u in enumerate(us):
            mask[r, seen_warm(u)] = True
        for w in WS:
            S = (1 - w) * zA + w * zT
            S[mask] = -float('inf')
            top = warm_positions[torch.topk(S, 10, dim=1).indices.numpy()]
            for r, t in enumerate(ts):
                rec[w] += recall_at_k(top[r].tolist(), int(t), 10)
                ndcg[w] += ndcg_at_k(top[r].tolist(), int(t), 10)
    n = len(users)
    return {w: (round(rec[w] / n, 4), round(ndcg[w] / n, 4)) for w in WS}

# ---- mode 2: full catalog, warm blend + cold two-tower with offset b ----
def score_mixed(d, bs, chunk=128):
    users, trues = d['user_pos'].values, d['item_pos'].values
    rec = {b: 0.0 for b in bs}
    ndcg = {b: 0.0 for b in bs}
    for s0 in tqdm(range(0, len(users), chunk), desc='mixed', leave=False):
        us, ts = users[s0:s0 + chunk], trues[s0:s0 + chunk]
        ut = torch.as_tensor(us)
        zA = z(UA[ut] @ IA)
        sT = UT[ut] @ IT
        m, sd = sT.mean(1, keepdim=True), sT.std(1, keepdim=True).clamp_min(1e-8)
        zT = (sT - m) / sd
        zc = (UT[ut] @ ITc - m) / sd          # cold scores on the same scale as warm
        Sw = (1 - W_BLEND) * zA + W_BLEND * zT
        for r, u in enumerate(us):
            Sw[r, seen_warm(u)] = -float('inf')
        for b in bs:
            top = all_pos[torch.topk(torch.cat((Sw, zc + b), 1), 10, dim=1).indices.numpy()]
            for r, t in enumerate(ts):
                rec[b] += recall_at_k(top[r].tolist(), int(t), 10)
                ndcg[b] += ndcg_at_k(top[r].tolist(), int(t), 10)
    n = len(users)
    return {b: (round(rec[b] / n, 4), round(ndcg[b] / n, 4)) for b in bs}

def score_slots(d, ks, chunk=128):
    users, trues = d['user_pos'].values, d['item_pos'].values
    rec = {k: 0.0 for k in ks}
    ndcg = {k: 0.0 for k in ks}
    for s0 in tqdm(range(0, len(users), chunk), desc='slots', leave=False):
        us, ts = users[s0:s0 + chunk], trues[s0:s0 + chunk]
        ut = torch.as_tensor(us)
        zA = z(UA[ut] @ IA)
        sT = UT[ut] @ IT
        m, sd = sT.mean(1, keepdim=True), sT.std(1, keepdim=True).clamp_min(1e-8)
        Sw = (1 - W_BLEND) * zA + W_BLEND * ((sT - m) / sd)
        for r, u in enumerate(us):
            Sw[r, seen_warm(u)] = -float('inf')
        warm_top = torch.topk(Sw, 10, dim=1).indices.numpy()
        cold_top = torch.topk(UT[ut] @ ITc, max(ks), dim=1).indices.numpy()
        for k in ks:
            top = np.concatenate([warm_positions[warm_top[:, :10 - k]],
                                  cold_pos[cold_top[:, :k]]], axis=1)
            for r, t in enumerate(ts):
                rec[k] += recall_at_k(top[r].tolist(), int(t), 10)
                ndcg[k] += ndcg_at_k(top[r].tolist(), int(t), 10)
    n = len(users)
    return {k: (round(rec[k] / n, 4), round(ndcg[k] / n, 4)) for k in ks}

if SLOTS:
    if RUN_TEST:
        print('--- reserved cold slots, TEST (run once), w =', W_BLEND, '---')
        sets, ks = [('cold-target', cold_test), ('warm-target', warm_test)], [0, 1]
    else:
        print('--- reserved cold slots, validation, w =', W_BLEND, '---')
        sets, ks = [('cold-target', cold_valid), ('warm-target', warm_valid)], KS
    for name, d in sets:
        for k, r in score_slots(d, ks).items():
            print(name, f'k={k}:', r, flush=True)

elif MIXED:
    print('--- mixed catalog, validation, w =', W_BLEND, '---')
    for name, d in [('cold-target', cold_valid), ('warm-target', warm_valid)]:
        for b, r in score_mixed(d, BS).items():
            print(name, f'b={b}:', r, flush=True)
else:
    d = warm_test if RUN_TEST else warm_valid
    print('--- warm', 'test (run once, final w only)' if RUN_TEST else 'validation', '---')
    for w, r in score_blend(d).items():
        print(f'w={w}: {r}', flush=True)