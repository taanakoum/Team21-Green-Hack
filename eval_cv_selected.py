"""Offline entry point for the model selected by training-only grouped CV."""
from my_eval import main

if __name__ == "__main__":
    main("models/cv_selected.joblib")
