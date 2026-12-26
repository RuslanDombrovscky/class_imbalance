"""
Census Income Dataset (Adult) — полный пайплайн по заданию:
  1. Базовая модель предсказания income без учёта дисбаланса классов.
  2. Методы решения проблемы дисбаланса (class_weight, SMOTE, UnderSampler).
  3. Оценка и улучшение метрик (градиентный бустинг, подбор гиперпараметров,
     подбор порога классификации, итоговая таблица сравнения).

Запуск:  python adult_income.py
Зависимости:
    pip install pandas numpy scikit-learn imbalanced-learn
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42


# ----------------------------------------------------------------------
# 1. Загрузка данных и базовая модель (без учёта дисбаланса)
# ----------------------------------------------------------------------
def load_data():
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "adult/adult.data")
    cols = ["age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week",
            "native-country", "income"]

    df = pd.read_csv(url, header=None, names=cols,
                     na_values="?", skipinitialspace=True)
    df = df.dropna()                                  # "?" -> NaN -> удаление
    df["income"] = (df["income"] == ">50K").astype(int)

    print(f"Размер выборки: {df.shape}")
    print("Дисбаланс классов:")
    print(df["income"].value_counts(normalize=True).round(3))

    # fnlwgt — идентификатор переписи, не признак
    X = df.drop(columns=["income", "fnlwgt"])
    y = df["income"]

    cat_cols = X.select_dtypes(include="object").columns
    num_cols = X.columns.difference(cat_cols)

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return X, y, preprocess


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2,
                            random_state=RANDOM_STATE, stratify=y)


def evaluate(model, name, results):
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"\n===== {name} =====")
    print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision (класс >50K): {precision_score(y_test, pred):.4f}")
    print(f"Recall   (класс >50K): {recall_score(y_test, pred):.4f}")
    print(f"F1-score (класс >50K): {f1_score(y_test, pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, proba):.4f}")
    print("Матрица ошибок (строки — истинный класс):")
    print(confusion_matrix(y_test, pred))
    results.append({"model": name,
                    "accuracy": accuracy_score(y_test, pred),
                    "precision": precision_score(y_test, pred),
                    "recall": recall_score(y_test, pred),
                    "f1": f1_score(y_test, pred)})
    return proba


def tune_threshold(model):
    """Подбор порога по F1 на отложенной части train (без теста)."""
    X_cv, X_hold, y_cv, y_hold = train_test_split(
        X_train, y_train, test_size=0.25,
        random_state=7, stratify=y_train)
    mdl = clone(model)
    mdl.fit(X_cv, y_cv)
    proba_hold = mdl.predict_proba(X_hold)[:, 1]
    prec, rec, thr = precision_recall_curve(y_hold, proba_hold)
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return thr[int(np.argmax(f1s))]


def main():
    global X_train, X_test, y_train, y_test

    X, y, preprocess = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    results = []

    # ---------- ШАГ 1: базовая модель ----------
    print("\n" + "=" * 60)
    print("ШАГ 1. Базовая модель без учёта дисбаланса классов")
    print("=" * 60)
    base_lr = Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    evaluate(base_lr, "Базовая логрегрессия (без весов)", results)

    # ---------- ШАГ 2: методы борьбы с дисбалансом ----------
    print("\n" + "=" * 60)
    print("ШАГ 2. Методы решения проблемы дисбаланса классов")
    print("=" * 60)

    # Способ 1: веса классов
    lr_w = Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    evaluate(lr_w, "Логрегрессия + class_weight='balanced'", results)

    # Способ 2: SMOTE (оверсэмплинг minority-класса)
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    smote = ImbPipeline([
        ("prep", preprocess),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    evaluate(smote, "SMOTE + логрегрессия", results)

    # Способ 3: андерсэмплинг majority-класса
    from imblearn.under_sampling import RandomUnderSampler
    rus = ImbPipeline([
        ("prep", preprocess),
        ("rus", RandomUnderSampler(random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    evaluate(rus, "UnderSampler + логрегрессия", results)

    # ---------- ШАГ 3: улучшение метрик ----------
    print("\n" + "=" * 60)
    print("ШАГ 3. Улучшение метрик")
    print("=" * 60)

    param_grid = {
        "clf__max_iter": [200, 400],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [None, 6, 10],
        "clf__class_weight": [None, "balanced"],
    }
    pipe = Pipeline([
        ("prep", preprocess),
        ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])
    search = RandomizedSearchCV(pipe, param_grid, n_iter=8, cv=3,
                                scoring="f1", random_state=RANDOM_STATE,
                                n_jobs=-1)
    evaluate(search, "HistGradientBoosting + подбор параметров", results)
    best_model = search.best_estimator_
    print("Лучшие параметры:", search.best_params_)

    # Подбор оптимального порога классификации
    threshold = tune_threshold(best_model)
    proba = best_model.predict_proba(X_test)[:, 1]
    pred_t = (proba >= threshold).astype(int)
    print(f"\n----- Лучший boosting + оптимальный порог {threshold:.3f} -----")
    print(f"Accuracy : {accuracy_score(y_test, pred_t):.4f}")
    print(f"Precision (класс >50K): {precision_score(y_test, pred_t):.4f}")
    print(f"Recall   (класс >50K): {recall_score(y_test, pred_t):.4f}")
    print(f"F1-score (класс >50K): {f1_score(y_test, pred_t):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, proba):.4f}")
    print("Матрица ошибок:")
    print(confusion_matrix(y_test, pred_t))
    results.append({"model": "Boosting + оптимальный порог",
                    "accuracy": accuracy_score(y_test, pred_t),
                    "precision": precision_score(y_test, pred_t),
                    "recall": recall_score(y_test, pred_t),
                    "f1": f1_score(y_test, pred_t)})

    # ---------- Итоговая таблица ----------
    print("\n" + "=" * 60)
    print("ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ")
    print("=" * 60)
    summary = pd.DataFrame(results).round(4)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
