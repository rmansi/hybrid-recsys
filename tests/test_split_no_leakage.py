import pandas as pd
from recsys.data.split import leave_last_out

def test_no_train_after_test():
    df = pd.DataFrame({
        "user_id":   [1, 1, 1, 2, 2, 2],
        "item_id":   [10, 11, 12, 20, 21, 22],
        "timestamp": [1, 2, 3, 5, 6, 7],
    })
    train, valid, test = leave_last_out(df)
    assert len(test) == 2 and len(valid) == 2 and len(train) == 2
    t_test = test.set_index("user_id").timestamp
    for u, grp in train.groupby("user_id"):
        assert grp.timestamp.max() < t_test[u]