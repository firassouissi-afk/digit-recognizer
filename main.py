"""Compare classic ML classifiers on the sklearn digits dataset."""

from __future__ import annotations

import argparse
from pathlib import Path


def train_models() -> tuple[dict[str, float], object, object]:
    """Train SVM and k-NN and return accuracies and fitted estimators."""
    from sklearn.datasets import load_digits
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    data = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, random_state=42, stratify=data.target
    )
    models = {
        "svm": make_pipeline(StandardScaler(), SVC()),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    }
    scores = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        scores[name] = accuracy_score(y_test, model.predict(x_test))
    return scores, models["svm"], models["knn"]


def predict_pixels(model_path: Path, values: str) -> int:
    """Load a saved estimator and predict one 8x8 image."""
    import joblib

    pixels = [float(value) for value in values.split(",")]
    if len(pixels) != 64 or any(not 0 <= value <= 16 for value in pixels):
        raise ValueError("Provide 64 comma-separated pixel values in the range 0..16.")
    model = joblib.load(model_path)
    return int(model.predict([pixels])[0])


def main() -> None:
    """Train and evaluate models, or predict from pixel values."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    predict = commands.add_parser("predict")
    predict.add_argument("pixels")
    predict.add_argument("--model", type=Path, default=Path("digits_model.joblib"))
    args = parser.parse_args()
    try:
        if args.command == "train":
            import joblib
            from sklearn.datasets import load_digits
            from sklearn.metrics import confusion_matrix
            from sklearn.model_selection import train_test_split

            scores, svm, knn = train_models()
            print(f"Accuracy: {scores}")
            data = load_digits()
            x_train, x_test, y_train, y_test = train_test_split(
                data.data, data.target, test_size=0.25, random_state=42, stratify=data.target
            )
            chosen = svm if scores["svm"] >= scores["knn"] else knn
            print(confusion_matrix(y_test, chosen.predict(x_test)))
            joblib.dump(chosen.fit(x_train, y_train), "digits_model.joblib")
        else:
            print(predict_pixels(args.model, args.pixels))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
