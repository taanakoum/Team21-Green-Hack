import csv
from pathlib import Path
from time import perf_counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "tfidf_logreg.pkl"
SEED = 42


def main():
    print("Lecture des donnees...", flush=True)

    with DATA_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    texts = [row["text"] for row in rows]
    labels = [int(row["label"]) for row in rows]

    if not texts or set(labels) != {0, 1}:
        raise ValueError("Les donnees doivent contenir les classes 0 et 1.")

    # Les textes identiques, a la casse et aux espaces pres,
    # restent dans la meme partition pour eviter une fuite.
    groups = [" ".join(text.lower().split()) for text in texts]

    # Environ 80 % pour apprendre, 20 % pour valider.
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )
    train_idx, val_idx = next(
        splitter.split(texts, labels, groups=groups)
    )

    x_train = [texts[i] for i in train_idx]
    y_train = [labels[i] for i in train_idx]
    x_val = [texts[i] for i in val_idx]
    y_val = [labels[i] for i in val_idx]

    print(f"Exemples au total : {len(texts)}")
    print(f"Entrainement      : {len(x_train)}")
    print(f"Validation        : {len(x_val)}")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=2,
                max_features=100_000,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=2.0,
                solver="liblinear",
                max_iter=1000,
                random_state=SEED,
            ),
        ),
    ])

    print("\nEntrainement en cours...", flush=True)
    start = perf_counter()
    model.fit(x_train, y_train)
    print(f"Entrainement termine en {perf_counter() - start:.1f} s")

    predictions = model.predict(x_val)
    accuracy = accuracy_score(y_val, predictions)

    print(f"\nAccuracy de validation : {accuracy:.2%}\n")
    print(classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["safe", "unsafe"],
        digits=4,
        zero_division=0,
    ))

    print("Matrice de confusion :")
    print("Lignes = vraies classes ; colonnes = predictions ; ordre 0, 1")
    print(confusion_matrix(y_val, predictions, labels=[0, 1]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)

    print(f"\nModele sauvegarde : {MODEL_PATH}")
    print(f"Taille : {MODEL_PATH.stat().st_size / 1024**2:.2f} Mo")


if __name__ == "__main__":
    main()