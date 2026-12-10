import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from recsys.models.sampler import sample_triples



class MF(nn.Module):
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.U = nn.Embedding(n_users, dim)
        self.I = nn.Embedding(n_items, dim)
        nn.init.normal_(self.U.weight, std=0.01)
        nn.init.normal_(self.I.weight, std=0.01)

    def score(self, u, i):
        return (self.U(u) * self.I(i)).sum(-1)

def bpr_loss(model, u, pos, neg):
    return -F.logsigmoid(model.score(u, pos) - model.score(u, neg)).mean()

def train_mf(model, train, user_idx, item_idx, epochs=10, lr=1e-3,
             weight_decay=1e-5, batch_size=2048, seed=42, callback =None):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for epoch in range(epochs):
        # new negatives every epoch, as the guide asks
        u, pos, neg = sample_triples(train, user_idx, item_idx, seed=seed + epoch)
        loader = DataLoader(TensorDataset(u, pos, neg), batch_size=batch_size, shuffle=True)
        total = 0.0
        for bu, bp, bn in loader:
            opt.zero_grad()                  # clear gradients from the last batch
            loss = bpr_loss(model, bu, bp, bn)
            loss.backward()                  # compute gradients
            opt.step()                       # move the vectors to reduce the loss
            total += loss.item() * len(bu)
        print(f"epoch {epoch + 1}  loss {total / len(u):.4f}")
        if callback is not None:
            callback(epoch, model)
    return model

class MFRecommender:
    def __init__(self, model, train, user_idx, item_idx):
        self.model = model
        self.user_idx = user_idx
        self.item_ids = item_idx.index.to_numpy()   # item IDs, in row order
        # each user's training items, as row positions in the model
        self.seen = (train.groupby("user_id").item_id
                     .apply(lambda s: item_idx.loc[s].to_numpy()).to_dict())

    def recommend(self, user_id, k=10):
        if user_id not in self.user_idx.index:
            return []
        u = int(self.user_idx.loc[user_id])
        with torch.no_grad():
            scores = (self.model.U.weight[u] @ self.model.I.weight.T).numpy()
        scores[self.seen.get(user_id, [])] = -np.inf   # never recommend training items
        top = np.argsort(-scores)[:k]
        return list(self.item_ids[top])