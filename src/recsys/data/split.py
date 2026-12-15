import pandas as pd

def leave_last_out(df: pd.DataFrame):
    df = df.sort_values(["user_id", "timestamp"]).copy()
    df["rank_from_end"] = df.groupby("user_id").cumcount(ascending=False)
    test = df[df.rank_from_end == 0]
    valid = df[df.rank_from_end == 1]
    train = df[df.rank_from_end >= 2]
    return train, valid, test

def validation_folds(df, n_folds=3):
    df = df.sort_values(["user_id", "timestamp", "item_id"]).copy()
    df["rank_from_end"] = df.groupby("user_id").cumcount(ascending=False)
    folds = []
    for k in range(1, n_folds + 1):
        valid = df[df.rank_from_end == k]   # the k-th newest rating
        train = df[df.rank_from_end > k]    # everything older than it
        folds.append((train, valid))
    return folds