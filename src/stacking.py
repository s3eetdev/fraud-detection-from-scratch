import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def fit_stacking(oof, target, times, *, trials, seed):
    """Select a polynomial and logistic regression on a later slice of OOF."""
    split = np.searchsorted(times, times[4 * len(times) // 5])
    y_train, y_valid = target[:split], target[split:]
    if len(np.unique(y_train)) != 2 or len(np.unique(y_valid)) != 2:
        raise ValueError("Both classes are required in each stacking OOF partition")

    def logistic(**params):
        return LogisticRegression(max_iter=1000, random_state=seed, **params)

    degree_scores = {}
    for degree in range(1, 11):
        pipeline = make_pipeline(PolynomialFeatures(degree, include_bias=False), logistic())
        pipeline.fit(oof[:split], y_train)
        degree_scores[degree] = float(
            roc_auc_score(y_valid, pipeline.predict_proba(oof[split:])[:, 1])
        )
    degree = max(degree_scores, key=degree_scores.__getitem__)

    polynomial = PolynomialFeatures(degree, include_bias=False)
    X_train = polynomial.fit_transform(oof[:split])
    X_valid = polynomial.transform(oof[split:])

    def objective(trial):
        model = logistic(
            C=trial.suggest_float("C", 1e-3, 100, log=True),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        )
        model.fit(X_train, y_train)
        return roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.enqueue_trial({"C": 1.0, "class_weight": None})
    study.optimize(objective, n_trials=trials)
    del X_train, X_valid

    pipeline = make_pipeline(
        PolynomialFeatures(degree, include_bias=False), logistic(**study.best_params)
    )
    pipeline.fit(oof, target)
    return pipeline, {
        "degree": degree,
        "degree_roc_auc": degree_scores,
        "best_params": study.best_params,
        "oof_validation_roc_auc": study.best_value,
    }
