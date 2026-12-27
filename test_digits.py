import numpy as np
from sklearn.svm import SVC

from predict import as_text
from train import load_split


def test_split_sizes_and_classes():
    X_train, X_test, y_train, y_test = load_split()
    assert len(X_train) + len(X_test) == 1797
    assert X_train.shape[1] == 64
    assert set(y_train) == set(y_test) == set(range(10))


def test_split_is_repeatable():
    assert np.array_equal(load_split()[1], load_split()[1])


def test_model_beats_95_percent():
    X_train, X_test, y_train, y_test = load_split()
    assert SVC().fit(X_train, y_train).score(X_test, y_test) > 0.95


def test_text_drawing_covers_full_pixel_range():
    text = as_text(np.linspace(0, 16, 64))
    lines = text.split("\n")
    assert len(lines) == 8 and all(len(line) == 16 for line in lines)
    assert text[0] == " " and text[-1] == "@"
