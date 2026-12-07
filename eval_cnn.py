"""Server entry point for the compact CNN with NumPy-only CPU inference."""
from my_eval import main

if __name__ == "__main__":
    main("models/cnn.joblib")
