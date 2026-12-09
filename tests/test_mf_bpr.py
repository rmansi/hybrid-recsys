from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from recsys.data.split import leave_last_out
from recsys.models.mf_bpr import MF, bpr_loss, train_mf
from recsys.models.sampler import make_index, sample_triples


def small_data():
    # 3 users, 6 items, 2 training ratings per user
    return pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3],
        "item_id": [10, 11, 12, 13, 14, 15],
        "timestamp": [1, 2, 3, 4, 5, 6],
    })


def test_sampler_negatives_are_not_positives():
    df = small_data()
    user_idx, item_idx = make_index(df)
    u, pos, neg = sample_triples(df, user_idx, item_idx, seed=0)
    assert len(u) == len(df)
    positives = set(zip(u.tolist(), pos.tolist()))
    for a, b in zip(u.tolist(), neg.tolist()):
        assert (a, b) not in positives


def test_mf_score_shape():
    model = MF(n_users=3, n_items=6, dim=4)
    u = torch.tensor([0, 1, 2])
    i = torch.tensor([0, 1, 2])
    assert model.score(u, i).shape == (3,)


def test_bpr_loss_starts_near_log2():
    # with near-zero starting vectors, the loss should be about -log(0.5)
    model = MF(n_users=3, n_items=6, dim=4)
    u = torch.tensor([0, 1, 2])
    pos = torch.tensor([0, 1, 2])
    neg = torch.tensor([3, 4, 5])
    loss = bpr_loss(model, u, pos, neg).item()
    assert loss == pytest.approx(np.log(2), abs=0.01)


def test_training_reduces_loss():
    df = small_data()
    user_idx, item_idx = make_index(df)
    model = MF(n_users=len(user_idx), n_items=len(item_idx), dim=8)
    u, pos, neg = sample_triples(df, user_idx, item_idx, seed=0)
    before = bpr_loss(model, u, pos, neg).item()
    train_mf(model, df, user_idx, item_idx, epochs=20, lr=1e-2, batch_size=4)
    after = bpr_loss(model, u, pos, neg).item()
    assert after < before


@pytest.mark.skipif(
    not Path("data/processed/ml100k_5core.parquet").exists(),
    reason="needs the processed MovieLens data",
)
def test_real_data_sampler_no_leak():
    f = pd.read_parquet("data/processed/ml100k_5core.parquet")
    train, _, _ = leave_last_out(f)
    user_idx, item_idx = make_index(f)
    u, pos, neg = sample_triples(train, user_idx, item_idx)
    assert len(u) == len(train)
    positives = set(zip(u.tolist(), pos.tolist()))
    assert sum((a, b) in positives for a, b in zip(u.tolist(), neg.tolist())) == 0