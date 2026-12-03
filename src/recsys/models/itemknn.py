import numpy as np
import pandas as pd
import scipy.sparse as sp

class ItemKNN:
    def fit(self, train: pd.DataFrame):
        self.user_ids = train.user_id.unique()
        self.item_ids = train.item_id.unique()
        u_idx = pd.Index(self.user_ids).get_indexer(train.user_id)
        i_idx = pd.Index(self.item_ids).get_indexer(train.item_id)

        # user x item matrix: 1 where the user rated the item
        X = sp.csr_matrix(
            (np.ones(len(train)), (u_idx, i_idx)),
            shape=(len(self.user_ids), len(self.item_ids)),
        )
        self.user_items = X

        # cosine similarity between item columns
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0))).ravel()
        norms[norms == 0] = 1.0
        Xn = X @ sp.diags(1.0 / norms)
        sim = (Xn.T @ Xn).toarray()
        np.fill_diagonal(sim, 0.0)  # an item isn't its own neighbor
        self.sim = sim

        self.user_pos = {u: i for i, u in enumerate(self.user_ids)}
        return self

    def recommend(self, user_id, k=10):
        if user_id not in self.user_pos:
            return []  # no history: a popularity fallback comes later
        row = self.user_items[self.user_pos[user_id]]
        scores = np.asarray(row @ self.sim).ravel()
        scores[row.indices] = -np.inf  # never recommend items already seen
        top = np.argsort(-scores)[:k]
        return list(self.item_ids[top])