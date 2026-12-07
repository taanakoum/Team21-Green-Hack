"""Offline CPU-only BiLSTM inference, using a verified NumPy forward pass."""
from my_eval import main

if __name__ == "__main__":
    main("models/lstm.joblib")
