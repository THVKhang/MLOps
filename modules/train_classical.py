# modules/train_classical.py
import numpy as np
import os
import joblib
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from modules.metrics import calculate_metrics, EvalResult, print_result, plot_confusion_matrix

def get_model(model_type: str, C: float = 1.0, alpha: float = 1.0, max_iter: int = 500, random_state: int = 42) -> BaseEstimator:

    if model_type == "logistic_regression":
        return LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)
    elif model_type == "naive_bayes":
        return MultinomialNB(alpha=alpha)
    elif model_type == "svm":
        return LinearSVC(C=C, max_iter=max_iter, dual=False, random_state=random_state)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
def train_eval(
    model: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_type: str | None = None,
) -> EvalResult:
    # 1. Huấn luyện dựa trên model được truyền vào
    model.fit(X_train, y_train)

    # 2. Dự đoán
    y_pred = model.predict(X_test)

    # 3. Dùng hàm calculate_metrics của bạn để tính đủ 4 chỉ số
    return calculate_metrics(y_test, y_pred)

# --- PHẦN TEST VỚI DUMMY FEATURES ---
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    print("--- Bắt đầu test khung Train/Eval với Dummy Features ---")
    
    # 1. Tạo ma trận dummy (mô phỏng TF-IDF)
    X_dummy, y_dummy = make_classification(
        n_samples=500, n_features=100, n_classes=4, n_informative=10, random_state=42
    )

    X_dummy = np.abs(X_dummy)

    X_train, X_test, y_train, y_test = train_test_split(
        X_dummy, y_dummy, test_size=0.2, random_state=42
    )

    # 2. Chạy thử với Logistic Regression
    print("\n[Test 1] Khởi tạo Logistic Regression...")
    model_lr = get_model("logistic_regression")
    result_lr = train_eval(model_lr, X_train, y_train, X_test, y_test)
    print("Kết quả:", print_result(result_lr))

    # 3. Chạy thử với Naive Bayes (Chứng minh khung nhận mọi model)
    print("\n[Test 2] Khởi tạo Naive Bayes...")
    model_nb = get_model("naive_bayes")
    result_nb = train_eval(model_nb, X_train, y_train, X_test, y_test)
    print("Kết quả:", print_result(result_nb))

def train_eval_with_tuning(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list,
    save: str = "results",
    model_save: str = "models"
) -> EvalResult:
    """
    Hàm thực hiện Tuning nhẹ, dự đoán và xuất Confusion Matrix.
    """
    print(f"\n--- Tuning model: {model_type.upper()} ---")

    # 1. Configure parameter grid (expanded search space)
    if model_type == "logistic_regression":
        model = get_model(model_type)
        param_grid = {
            'C': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            'class_weight': [None, 'balanced'],
            'solver': ['lbfgs', 'saga'],
        }
    elif model_type == "svm":
        model = get_model(model_type)
        param_grid = {
            'C': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            'class_weight': [None, 'balanced'],
        }
    elif model_type == "naive_bayes":
        model = get_model(model_type)
        param_grid = {'alpha': [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]}

    # 2. GridSearchCV with 5-fold cross-validation (scoring: F1-weighted)
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    print(f"Best parameters found: {grid_search.best_params_}")

    os.makedirs(model_save, exist_ok=True)
    model_save_path = os.path.join(model_save, f"{model_type}_best.pkl")
    joblib.dump(best_model, model_save_path)
    print(f"Saved model to: {model_save_path}")

    # 3. Dự đoán trên tập Test
    y_pred = best_model.predict(X_test)

    # 4. Tính toán Metrics
    result = calculate_metrics(y_test, y_pred)

    # 5. Vẽ và lưu Confusion Matrix
    os.makedirs(save, exist_ok=True)
    save_path = os.path.join(save, f"cm_{model_type}.png")
    plot_confusion_matrix(y_test, y_pred, class_names, save_path, title=f"Confusion Matrix - {model_type.upper()}")

    return result

# --- PHẦN TEST VỚI DUMMY FEATURES (TUNING) ---
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    print("--- Bắt đầu test khung Train/Tuning/Eval ---")
    
    # Tạo data giả (4 classes)
    X_dummy, y_dummy = make_classification(n_samples=500, n_features=100, n_classes=4, n_informative=10, random_state=42)
    X_dummy = np.abs(X_dummy) # Ép số dương cho Naive Bayes
    X_train, X_test, y_train, y_test = train_test_split(X_dummy, y_dummy, test_size=0.2, random_state=42)
    
    # Tên của 4 class giả định
    dummy_classes = ["Class 0", "Class 1", "Class 2", "Class 3"]

    # Chạy thử quy trình cho Logistic Regression
    res_lr = train_eval_with_tuning("logistic_regression", X_train, y_train, X_test, y_test, dummy_classes)
    print("Kết quả LR:", print_result(res_lr))

    # Chạy thử quy trình cho Naive Bayes
    res_nb = train_eval_with_tuning("naive_bayes", X_train, y_train, X_test, y_test, dummy_classes)
    print("Kết quả NB:", print_result(res_nb))
