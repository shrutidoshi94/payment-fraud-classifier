import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def test_pr_auc_uses_scores_not_labels():
    y = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9])
    hard = (scores > 0.5).astype(int)
    assert average_precision_score(y, scores) >= average_precision_score(y, hard)
    assert 0.0 <= roc_auc_score(y, scores) <= 1.0
