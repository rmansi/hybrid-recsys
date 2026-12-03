import pandas as pd

class Popularity:
    def fit(self, train: pd.DataFrame):
        self.order =  train.item_id.value_counts().index.tolist()
        self.seen = train.groupby("user_id").item_id.apply(set).to_dict()
        return self

    def recommend(self, user_id, k=10):
        seen = self.seen.get(user_id, set())
        out = []
        for item in self.order:
            if item not in seen:
                out.append(item)
                if len(out) == k:
                    break
        return out

