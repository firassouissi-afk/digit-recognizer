# Digit Recognizer

Compares classic SVM and k-NN classifiers on scikit-learn's built-in handwritten digit dataset.

## Features

- Train/test split with fixed random seed
- Accuracy and confusion matrix
- Save the better model and predict from 64 pixel values

## Tech stack

Python 3.10+, scikit-learn, and joblib.

## Installation

```console
python -m pip install -r requirements.txt
```

## Usage

```console
python main.py train
python main.py predict "$(python -c "print(','.join(['0'] * 64))")"
```

Provide exactly 64 comma-separated values from the 8x8 digit image; values are in the dataset's 0..16 range.

## How it works

The app compares an RBF SVM and a 3-neighbor classifier using the same stratified split, reports confusion matrices, and persists the higher-accuracy estimator with joblib.

## Project structure

```text
23-digit-recognizer/
├── main.py
└── tests/
    └── test_digits.py
```

## Running the tests

```console
python -m pytest
```

## Possible improvements

- Add model cross-validation and parameter search
- Accept image files and visualize predictions

## License (MIT)

See [LICENSE](LICENSE).
