import csv
import json
import os
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "tfidf_logreg.pkl"


def main():
    data_path = Path(
        os.environ.get("GREENAIHACK_TEST_DATA")
        or ROOT / "data" / "sample.csv"
    )

    if not data_path.is_file():
        raise FileNotFoundError(f"CSV introuvable : {data_path}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Modele introuvable : {MODEL_PATH}")

    with data_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError("Le CSV doit contenir une colonne text.")
        texts = [row["text"] for row in reader]

    # Charger le modele une seule fois.
    model = joblib.load(MODEL_PATH)

    # Predire tous les textes en une seule operation.
    predictions = model.predict(texts).tolist() if texts else []

    if len(predictions) != len(texts):
        raise ValueError("Nombre de predictions incorrect.")

    if any(type(p) is not int or p not in (0, 1) for p in predictions):
        raise ValueError("Les predictions doivent etre des entiers 0 ou 1.")

    output_path = ROOT / "predictions.json"
    output_path.write_text(
        json.dumps({"predictions": predictions}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()