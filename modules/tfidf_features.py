import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(
    train_texts,
    test_texts,
    *,
    max_features: int = 10000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2,
):
    """Build TF-IDF features for train/test and return sparse float32 matrices."""

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
    )
    X_train_sparse = vectorizer.fit_transform(train_texts)
    X_test_sparse = vectorizer.transform(test_texts)

    # Keep sparse to save RAM and cast to float32
    X_train = X_train_sparse.astype(np.float32)
    X_test = X_test_sparse.astype(np.float32)

    return X_train, X_test, vectorizer


def save_features_npy(
    X_train,
    X_test,
    *,
    feature_dir: str = "features",
    train_name: str = "tfidf_train.npy",
    test_name: str = "tfidf_test.npy",
):
    """Save train/test feature arrays/matrices to files."""
    import scipy.sparse as sp

    os.makedirs(feature_dir, exist_ok=True)
    train_path = os.path.join(feature_dir, train_name)
    test_path = os.path.join(feature_dir, test_name)

    if sp.issparse(X_train):
        sp.save_npz(train_path, X_train)
        sp.save_npz(test_path, X_test)
    else:
        np.save(train_path, X_train)
        np.save(test_path, X_test)
    print(f"Features saved successfully:\n- {train_path}\n- {test_path}")

    return train_path, test_path


def load_features_npy(
    *,
    feature_dir: str = "features",
    train_name: str = "tfidf_train.npy",
    test_name: str = "tfidf_test.npy",
):
    """Load train/test features, supporting both sparse and dense formats."""
    import scipy.sparse as sp

    train_path = os.path.join(feature_dir, train_name)
    test_path = os.path.join(feature_dir, test_name)

    try:
        # Attempt to load as scipy sparse matrix
        return sp.load_npz(train_path), sp.load_npz(test_path)
    except Exception:
        # Fall back to dense numpy array loading
        return np.load(train_path), np.load(test_path)
