import sys
import numpy as np
import pandas as pd
import torch
from recsys.data.split import leave_last_out
from recsys.eval.metrics import recall_at_k, ndcg_at_k
from recsys.models.two_tower import ItemTower, UserTower

# ---- settings: change these to experiment ----
SEED, MODEL_SEED, DROP, LR, EPOCHS, BATCH, TEMP = 42, 42 , 0.2, 3e-3, 30, 1024, 0.05
LOGQ = True   # True = popularity correction for in-batch negatives
RUN_TEST = "--test" in sys.argv   # test is only scored when you pass --test

# ---- data ----
items = pd.read_csv('data/raw/u.item', sep='|', header=None, encoding='latin-1').set_index(0)
df = pd.read_parquet('data/processed/ml100k_5core.parquet')
rng = np.random.default_rng(SEED)
all_items = df['item_id'].unique()
cold_items = set(rng.choice(all_items, size=int(round(0.10 * len(all_items))), replace=False))
train, valid, test = leave_last_out(df)
warm_train = train[~train['item_id'].isin(cold_items)]
warm_valid = valid[~valid['item_id'].isin(cold_items)]
warm_test = test[~test['item_id'].isin(cold_items)]
cold_test = test[test['item_id'].isin(cold_items)]

all_ids = np.sort(df['item_id'].unique())
user_ids = np.sort(df['user_id'].unique())
user_pos = {u: i for i, u in enumerate(user_ids)}
pos_of_item = {iid: i for i, iid in enumerate(all_ids)}
genre_flags = items.loc[all_ids, list(range(5, 24))].to_numpy(dtype=np.float32)

warm_ids = np.sort(warm_train['item_id'].unique())
UNK = len(warm_ids)
warm_pos = {iid: i for i, iid in enumerate(warm_ids)}
id_index = np.array([warm_pos.get(iid, UNK) for iid in all_ids])

hist = np.zeros((len(user_ids), 19), dtype=np.float32)
cnt = np.zeros(len(user_ids), dtype=np.float32)
for u, i in zip(warm_train['user_id'], warm_train['item_id']):
    hist[user_pos[u]] += genre_flags[pos_of_item[i]]
    cnt[user_pos[u]] += 1
user_genre = hist / np.maximum(cnt, 1)[:, None]

seen = warm_train.groupby('user_id')['item_id'].apply(set).to_dict()
cold_rows = torch.tensor([pos_of_item[i] for i in cold_items], dtype=torch.long)

# popularity log-frequency per item row (training data only)
freq_counts = warm_train['item_id'].value_counts()
freq = np.array([freq_counts.get(i, 0) for i in all_ids], dtype=np.float32) / len(warm_train)
log_q = torch.log(torch.tensor(np.maximum(freq, 1e-9)))

# training tensors
u_idx = torch.tensor([user_pos[u] for u in warm_train['user_id']])
p_idx = torch.tensor([pos_of_item[i] for i in warm_train['item_id']])
G = torch.tensor(genre_flags)
TE = torch.tensor(np.load('data/processed/title_emb.npy')[all_ids - 1])
UG = torch.tensor(user_genre)
id_map = torch.tensor(id_index)

# ---- model ----
torch.manual_seed(MODEL_SEED)
item_tower = ItemTower(len(warm_ids))
user_tower = UserTower(len(user_ids))
opt = torch.optim.Adam(list(item_tower.parameters()) + list(user_tower.parameters()), lr=LR)

def loss_fn(uv, iv, item_id, logq_batch):
    logits = uv @ iv.T / TEMP
    if LOGQ:
        logits = logits - logq_batch[None, :]
    same = item_id[:, None] == item_id[None, :]
    eye = torch.eye(len(item_id), dtype=torch.bool)
    logits = logits.masked_fill(same & ~eye, float('-inf'))
    labels = torch.arange(len(uv))
    return torch.nn.functional.cross_entropy(logits, labels)

for epoch in range(EPOCHS):
    perm = torch.randperm(len(u_idx))
    total, n = 0.0, 0
    for s in range(0, len(perm), BATCH):
        b = perm[s:s + BATCH]
        u, p = u_idx[b], p_idx[b]
        item_id = id_map[p].clone()
        item_id[torch.rand(len(b)) < DROP] = UNK
        uv = user_tower(u, UG[u])
        iv = item_tower(item_id, G[p], TE[p])
        loss = loss_fn(uv, iv, item_id, log_q[p])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        n += 1
    if (epoch + 1) % 10 == 0:
        print('epoch', epoch + 1, 'loss', round(total / n, 4))

# ---- scoring (vectors are recomputed inside, so no stale copies) ----
def score_two_tower(test_df, allow_cold):
    with torch.no_grad():
        IV = item_tower(torch.tensor(id_index), G, TE)
        UV = user_tower(torch.arange(len(user_ids)), UG)
        rec, ndcg, n = 0.0, 0.0, 0
        for u, true_item in zip(test_df['user_id'], test_df['item_id']):
            s = UV[user_pos[u]] @ IV.T
            seen_rows = torch.tensor([pos_of_item[i] for i in seen.get(u, ())], dtype=torch.long)
            s[seen_rows] = -float('inf')
            if not allow_cold:
                s[cold_rows] = -float('inf')
            top = all_ids[torch.topk(s, 10).indices.numpy()].tolist()
            rec += recall_at_k(top, true_item, 10)
            ndcg += ndcg_at_k(top, true_item, 10)
            n += 1
    return round(rec / n, 4), round(ndcg / n, 4)

pop = warm_train['item_id'].value_counts()
def score_popularity(test_df):
    rec, ndcg, n = 0.0, 0.0, 0
    for u, true_item in zip(test_df['user_id'], test_df['item_id']):
        seen_u = seen.get(u, set())
        top = [i for i in pop.index if i not in seen_u][:10]
        rec += recall_at_k(top, true_item, 10)
        ndcg += ndcg_at_k(top, true_item, 10)
        n += 1
    return round(rec / n, 4), round(ndcg / n, 4)

print('--- validation (warm items) ---')
print('two-tower:', score_two_tower(warm_valid, allow_cold=False))
print('popularity:', score_popularity(warm_valid))

cold_valid = valid[valid['item_id'].isin(cold_items)]
print('two-tower, cold valid:', score_two_tower(cold_valid, allow_cold=True))

if RUN_TEST:
    print('--- test (run once, final models only) ---')
    print('two-tower, warm test:', score_two_tower(warm_test, allow_cold=False))
    print('two-tower, cold test:', score_two_tower(cold_test, allow_cold=True))
    print('popularity, warm test:', score_popularity(warm_test))