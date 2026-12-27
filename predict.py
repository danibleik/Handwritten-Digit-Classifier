"""Show one digit from the test set and what the trained model thinks it is.

Run:  python predict.py --index 5
"""

import argparse

import joblib

from train import MODEL_PATH, load_split

SHADES = " .:-=+*#%@"


def as_text(image):
    """Draw an 8x8 image (pixel values 0-16) with text characters."""
    rows = image.reshape(8, 8)
    return "\n".join(
        "".join(SHADES[int(p / 16 * (len(SHADES) - 1))] * 2 for p in row)
        for row in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=int, default=0, help="which test image to use")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        parser.error("no trained model yet, run: python train.py")
    _, X_test, _, y_test = load_split()
    if not 0 <= args.index < len(X_test):
        parser.error(f"--index must be between 0 and {len(X_test) - 1}")

    model = joblib.load(MODEL_PATH)
    image = X_test[args.index]
    print(as_text(image))
    print(f"\nPredicted: {model.predict([image])[0]}   Actual: {y_test[args.index]}")


if __name__ == "__main__":
    main()
