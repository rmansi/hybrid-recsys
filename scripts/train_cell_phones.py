import sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from recsys.data.split import leave_last_out
from recsys.eval.metrics import recall_at_k, ndcg_at_k
from recsys.models.two_tower import ItemTower, UserTower

SEED, MODEL_SEED, DROP, LR, EPOCHS, BATCH, TEMP = 42, 42, 0.8, 3e-3, 30, 1024, 0.05
LOGQ = True
RUN_TEST = "--test" in sys.argv
SAVE = "--save" in sys.argv
P = 'data/processed/'

# ---- data ----
df = pd.read_parquet(P + 'cell_phones_5core.parquet')
item_ids = np.load(P + 'cell_phones_item_ids.npy')
emb = np.load(P + 'cell_phones_text_emb.npy')
flags = np.load(P + 'cell_phones_subcat.npy')
user_ids = np.sort(df['user_id'].unique())
N, U, K = len(item_ids), len(user_ids), flags.shape[1]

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
print('warm train:', len(warm_train), 'warm valid:', len(warm_valid), 'warm test:', len(warm_test),
      'cold valid:', len(cold_valid), 'cold test:', len(cold_test))

warm_positions = np.where(~is_cold)[0]
W = len(warm_positions)
UNK = W
id_index = np.full(N, UNK, dtype=np.int64)
id_index[warm_positions] = np.arange(W)

# user-item matrix from warm training data (used for history, seen items, popularity)
M = csr_matrix((np.ones(len(warm_train), dtype=np.float32),
                (warm_train['user_pos'].values, warm_train['item_pos'].values)), shape=(U, N))
cnt = np.asarray(M.sum(axis=0)).ravel()
freq = cnt / cnt.sum()
log_q = torch.tensor(np.log(np.maximum(freq, 1e-9)), dtype=torch.float32)
hist = M @ flags
ucnt = np.asarray(M.sum(axis=1)).ravel()
user_genre = (hist / np.maximum(ucnt, 1)[:, None]).astype(np.float32)

u_idx = torch.tensor(warm_train['user_pos'].values, dtype=torch.long)
p_idx = torch.tensor(warm_train['item_pos'].values, dtype=torch.long)
G = torch.tensor(flags)
TE = torch.tensor(emb)
UG = torch.tensor(user_genre)
id_map = torch.tensor(id_index)
cold_t = torch.tensor(cold_pos, dtype=torch.long)

# ---- model ----
torch.manual_seed(MODEL_SEED)
item_tower = ItemTower(W, n_genres=K, sparse=True)
user_tower = UserTower(U, n_genres=K, sparse=True)
sparse_params = list(item_tower.id.parameters()) + list(user_tower.id.parameters())
dense_params = (list(item_tower.genre.parameters()) + list(item_tower.text.parameters())
                + list(item_tower.mlp.parameters()) + list(user_tower.genre.parameters())
                + list(user_tower.mlp.parameters()))
opt_sparse = torch.optim.SparseAdam(sparse_params, lr=LR)
opt_dense = torch.optim.Adam(dense_params, lr=LR)

def loss_fn(uv, iv, item_id, logq_batch):
    logits = uv @ iv.T / TEMP
    if LOGQ:
        logits = logits - logq_batch[None, :]
    same = item_id[:, None] == item_id[None, :]
    eye = torch.eye(len(item_id), dtype=torch.bool)
    logits = logits.masked_fill(same & ~eye, float('-inf'))
    labels = torch.arange(len(uv))
    return F.cross_entropy(logits, labels)

for epoch in tqdm(range(EPOCHS), desc='epochs'):
    perm = torch.randperm(len(u_idx))
    total, n = 0.0, 0
    for s in tqdm(range(0, len(perm), BATCH), desc=f'epoch {epoch + 1}', leave=False):
        b = perm[s:s + BATCH]
        u, p = u_idx[b], p_idx[b]
        item_id = id_map[p].clone()
        item_id[torch.rand(len(b)) < DROP] = UNK
        uv = user_tower(u, UG[u])
        iv = item_tower(item_id, G[p], TE[p])
        loss = loss_fn(uv, iv, item_id, log_q[p])
        opt_sparse.zero_grad()
        opt_dense.zero_grad()
        loss.backward()
        opt_sparse.step()
        opt_dense.step()
        total += loss.item()
        n += 1
    if (epoch + 1) % 5 == 0:
        tqdm.write(f'epoch {epoch + 1} loss {total / n:.4f}')

if SAVE:
    with torch.no_grad():
        np.save(P + f'tt_item_vecs_seed{MODEL_SEED}.npy',
                item_tower(torch.tensor(id_index), G, TE).numpy())
        np.save(P + f'tt_user_vecs_seed{MODEL_SEED}.npy',
                user_tower(torch.arange(U), UG).numpy())
    torch.save({'item': item_tower.state_dict(), 'user': user_tower.state_dict()},
               P + f'tt_weights_seed{MODEL_SEED}.pt')
    print('saved two-tower vectors and weights, seed', MODEL_SEED)


# ---- scoring (batched; vectors computed inside, so nothing is stale) ----
def score_two_tower(d, allow_cold, chunk=256):
    with torch.no_grad():
        IV = item_tower(torch.tensor(id_index), G, TE)
        UV = user_tower(torch.arange(U), UG)
    users = d['user_pos'].values
    trues = d['item_pos'].values
    rec, ndcg = 0.0, 0.0
    for s0 in tqdm(range(0, len(users), chunk), desc='scoring', leave=False):
        us = users[s0:s0 + chunk]
        ts = trues[s0:s0 + chunk]
        with torch.no_grad():
            S = UV[torch.tensor(us)] @ IV.T
            for r, u in enumerate(us):
                seen = M.indices[M.indptr[u]:M.indptr[u + 1]]
                S[r, torch.as_tensor(seen, dtype=torch.long)] = -float('inf')
            if not allow_cold:
                S[:, cold_t] = -float('inf')
            top = torch.topk(S, 10, dim=1).indices.tolist()
        for r, t in enumerate(ts):
            rec += recall_at_k(top[r], int(t), 10)
            ndcg += ndcg_at_k(top[r], int(t), 10)
    n = len(users)
    return round(rec / n, 4), round(ndcg / n, 4)

pop_order = [int(p) for p in np.argsort(-cnt) if not is_cold[p]]
def score_popularity(d):
    rec, ndcg = 0.0, 0.0
    for u, t in tqdm(zip(d['user_pos'].values, d['item_pos'].values), total=len(d), desc='popularity', leave=False):
        seen = set(M.indices[M.indptr[u]:M.indptr[u + 1]].tolist())
        top = []
        for p in pop_order:
            if p not in seen:
                top.append(p)
                if len(top) == 10:
                    break
        rec += recall_at_k(top, int(t), 10)
        ndcg += ndcg_at_k(top, int(t), 10)
    n = len(d)
    return round(rec / n, 4), round(ndcg / n, 4)

print('--- validation (warm items) ---')
print('two-tower:', score_two_tower(warm_valid, allow_cold=False), flush=True)
print('popularity:', score_popularity(warm_valid), flush=True)
print('two-tower, cold valid:', score_two_tower(cold_valid, allow_cold=True), flush=True)

if RUN_TEST:
    print('--- test (run once, final settings only) ---')
    print('two-tower, warm test:', score_two_tower(warm_test, allow_cold=False), flush=True)
    print('two-tower, cold test:', score_two_tower(cold_test, allow_cold=True), flush=True)
    print('popularity, warm test:', score_popularity(warm_test), flush=True)