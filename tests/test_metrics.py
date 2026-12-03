import pytest
from recsys.eval.metrics import recall_at_k, ndcg_at_k

def test_recall():
    assert recall_at_k([5,3,9], 9, k=2) == 0.0
    assert recall_at_k([5,3,9], 9, k=3) == 1.0
    assert recall_at_k([5,3,9], 42, k=3) == 0.0

def test_ndcg():
    assert ndcg_at_k([5, 3, 9], 5, k=3) == pytest.approx(1.0)
    assert ndcg_at_k([5, 3, 9], 3, k=3) == pytest.approx(0.6309, abs=1e-4)
    assert ndcg_at_k([5, 3, 9], 9, k=3) == pytest.approx(0.5)
    assert ndcg_at_k([5, 3, 9], 42, k=3) == 0.0