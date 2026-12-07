"""Offline entry point for NB C=16 refitted on the audited training pool."""
from my_eval import main

if __name__ == "__main__":
    main("models/nb16_audited.joblib")
