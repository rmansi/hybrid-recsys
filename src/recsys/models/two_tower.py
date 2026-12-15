import torch
import torch.nn as nn
import torch.nn.functional as F

class ItemTower(nn.Module):
    def __init__(self, n_items, n_genres=19, text_dim=384, dim=64, sparse=False):
        super().__init__()
        self.id = nn.Embedding(n_items + 1, dim, sparse=sparse)   # last row = cold / unknown item
        self.genre = nn.Linear(n_genres, dim)
        self.text = nn.Linear(text_dim, dim)
        self.mlp = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, item_idx, genre_flags, title_vec):
        x = torch.cat([self.id(item_idx), self.genre(genre_flags), self.text(title_vec)], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


class UserTower(nn.Module):
    def __init__(self, n_users, n_genres=19, dim=64, sparse=False):
        super().__init__()
        self.id = nn.Embedding(n_users, dim, sparse=sparse)
        self.genre = nn.Linear(n_genres, dim)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, user_idx, user_genre):
        x = torch.cat([self.id(user_idx), self.genre(user_genre)], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)

def in_batch_softmax_loss(user_vecs, item_vecs, item_idx, temperature=0.05):
    logits = user_vecs @ item_vecs.T / temperature
    same = item_idx[:, None] == item_idx[None, :]
    eye = torch.eye(len(item_idx), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same & ~eye, float('-inf'))
    labels = torch.arange(len(user_vecs), device=logits.device)
    return F.cross_entropy(logits, labels)