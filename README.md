# Handwritten digit classifier

A small machine learning project that reads 8x8 images of handwritten digits
(0 to 9) and predicts which digit each one shows. It compares three models with
scikit-learn, picks the best one and tests it on images it has never seen.

## Results

| Model | Cross-validation accuracy |
| --- | --- |
| Logistic regression | 96.8% |
| Random forest | 97.5% |
| **SVM (RBF kernel)** | **99.0%** |

The SVM was chosen. On the 360 test images it scored **98.9%**, with 4 mistakes.

![Confusion matrix](results/confusion_matrix.png)

The images it got wrong:

![Misclassified digits](results/mistakes.png)

## How it works

1. **Data:** the digits dataset included with scikit-learn, 1,797 images.
2. **Split:** 80% for training and 20% for the final test, with the same mix of digits in both.
3. **Tuning:** each model tries several settings with 5-fold cross-validation, using only the training images.
4. **Test:** only the winning model is run on the test images, so the score is a fair estimate.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py              # train, compare and save the best model
python predict.py --index 5  # show one test image and its prediction
python -m pytest             # run the tests
```

## Limits

The images are small, clean and centred. The model would need more varied data
and extra preparation steps to read digits from ordinary photos.
