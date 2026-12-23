"""A simple method without deep learning, for comparison: hand-made features and logistic regression."""
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .models import class_weights


def features(x):
    """Images: histogram of oriented gradients (edge directions in small cells). ECG windows: every fourth sample."""
    if x.ndim == 3:
        return np.stack([hog(cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA)) for i in x])
    return x[:, ::4]


def fit(x, y, strength=0.01):
    classes = int(y.max()) + 1
    weight = dict(enumerate(class_weights(y, classes)))
    # "C" is the older name of this setting; Colab does not have the newer one yet
    model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=500, class_weight=weight))
    return model.fit(features(x), y)


def predict(model, x):
    """Log-probabilities, one row per input, in the same form as the deep models' logits."""
    return model.predict_log_proba(features(x))
