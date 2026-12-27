"""Compare three classifiers on handwritten digits and save the best one.

Run:  python train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "digits.joblib"
RESULTS_DIR = ROOT / "results"


def load_split():
    """Return train and test images, keeping 20% aside for the final test."""
    X, y = load_digits(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def candidates():
    """Each model, with the settings to try for it."""
    return {
        "Logistic regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            {"logisticregression__C": [0.01, 0.1, 1]},
        ),
        "Random forest": (
            RandomForestClassifier(random_state=SEED),
            {"n_estimators": [100, 300], "max_depth": [None, 15]},
        ),
        "SVM (RBF kernel)": (
            SVC(),
            {"C": [1, 10], "gamma": ["scale", 0.001]},
        ),
    }


def select_model(X_train, y_train):
    """Tune every candidate with 5-fold cross-validation on the training set."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    searches = {}
    for name, (model, grid) in candidates().items():
        search = GridSearchCV(model, grid, cv=folds, scoring="accuracy", n_jobs=-1)
        searches[name] = search.fit(X_train, y_train)
        print(f"{name:<22} CV accuracy {search.best_score_:.4f}  {search.best_params_}")
    best = max(searches, key=lambda name: searches[name].best_score_)
    return best, searches


def save_figures(y_test, predicted, X_test):
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predicted, cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title("Confusion matrix on the test set")
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    wrong = (predicted != y_test).nonzero()[0][:8]
    if len(wrong) == 0:
        return
    fig, axes = plt.subplots(
        1, len(wrong), figsize=(1.6 * len(wrong), 2.2), squeeze=False
    )
    for ax, i in zip(axes[0], wrong):
        ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"true {y_test[i]}\nguess {predicted[i]}", fontsize=10)
        ax.axis("off")
    fig.savefig(RESULTS_DIR / "mistakes.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    X_train, X_test, y_train, y_test = load_split()
    best, searches = select_model(X_train, y_train)
    model = searches[best].best_estimator_

    # The test set is used once, only for the model chosen above.
    predicted = model.predict(X_test)
    metrics = {
        "best_model": best,
        "best_params": searches[best].best_params_,
        "cv_accuracy": {n: round(float(s.best_score_), 4) for n, s in searches.items()},
        "test_accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "test_macro_f1": round(float(f1_score(y_test, predicted, average="macro")), 4),
        "test_images": len(y_test),
        "test_mistakes": int((predicted != y_test).sum()),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_figures(y_test, predicted, X_test)
    joblib.dump(model, MODEL_PATH)
    print(f"\nBest: {best}. Test accuracy: {metrics['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()
