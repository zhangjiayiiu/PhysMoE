import numpy as np

from physmoe.metrics import compute_metrics


def test_metric_monotonic_consistency():
    y = np.array([[1.0, 2.0, 3.0]])
    p1 = np.array([[1.1, 2.1, 2.9]])
    p2 = np.array([[1.5, 2.5, 2.5]])
    persistence = np.array([[1.0, 1.0, 1.0]])
    m1 = compute_metrics(y, p1, persistence)
    m2 = compute_metrics(y, p2, persistence)
    assert m1["MSE"] < m2["MSE"]
    assert m1["nRMSE"] < m2["nRMSE"]
    assert m1["R2"] > m2["R2"]
    assert m1["FS"] > m2["FS"]
