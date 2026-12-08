import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

class ALS:
    def __init__(self, factors=64, regularization=0.05,iterations = 20, seed=42):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.seed = seed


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
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.seed
        )
        self.model.fit(self.X)
        return self

    def recommend(self, user_id, k=10):
        if user_id not in self.user_pos:
            return []
        p = self.user_pos[user_id]  # the model's row number, not the raw user ID
        ids, _ = self.model.recommend(p, self.X[p], N=k, filter_already_liked_items=True)
        return list(self.item_ids[ids])