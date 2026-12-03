import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

class ALS:
    def fit(self, train: pd.DataFrame):
        self.user_ids = train.user_id.unique()
        self.item_ids = train.item_id.unique()
        u = pd.Index(self.user_ids).get_indexer(train.user_id)
        i = pd.Index(self.item_ids).get_indexer(train.item_id)
        # users x items, float32, as implicit expects
        self.X = sp.csr_matrix(
            (np.ones(len(train), dtype=np.float32), (u, i)),
            shape=(len(self.user_ids), len(self.item_ids)),
        )
        self.user_pos = {uid: p for p, uid in enumerate(self.user_ids)}
        self.model = AlternatingLeastSquares(
            factors=64, regularization=0.05, iterations=20, random_state=42
        )
        self.model.fit(self.X)
        return self

    def recommend(self, user_id, k=10):
        if user_id not in self.user_pos:
            return []
        p = self.user_pos[user_id]  # the model's row number, not the raw user ID
        ids, _ = self.model.recommend(p, self.X[p], N=k, filter_already_liked_items=True)
        return list(self.item_ids[ids])