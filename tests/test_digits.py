"""Tests for classic digit-model training and input validation."""

import pytest

from main import predict_pixels, train_models


def test_svm_and_knn_train_with_useful_accuracy():
    """Both classical estimators learn the built-in digits dataset."""
    scores, _, _ = train_models()
    assert set(scores) == {"svm", "knn"}
    assert all(0.8 <= score <= 1.0 for score in scores.values())


def test_predict_rejects_wrong_pixel_count(tmp_path):
    """Malformed image vectors fail before loading a model."""
    with pytest.raises(ValueError, match="64 comma-separated"):
        predict_pixels(tmp_path / "missing.joblib", "1,2,3")
