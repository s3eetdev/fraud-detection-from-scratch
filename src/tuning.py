import optuna
from sklearn.metrics import roc_auc_score


def suggest_params(name, trial):
    integer, real, choice = trial.suggest_int, trial.suggest_float, trial.suggest_categorical
    if name == "xgboost":
        return {
            "max_depth": integer("max_depth", 10, 16),
            "max_bin": integer("max_bin", 90, 130),
            "learning_rate": real("learning_rate", 0.01, 0.05, log=True),
            "min_child_weight": real("min_child_weight", 50, 100),
            "gamma": real("gamma", 0, 5),
            "reg_lambda": real("reg_lambda", 0, 5),
            "reg_alpha": real("reg_alpha", 0, 5),
            "subsample": real("subsample", 0.2, 0.6),
            "colsample_bytree": real("colsample_bytree", 0.2, 0.7),
            "scale_pos_weight": real("scale_pos_weight", 1, 15),
        }
    if name == "lightgbm":
        return {
            "num_leaves": integer("num_leaves", 6, 10),
            "min_data_in_leaf": integer("min_data_in_leaf", 500, 2000),
            "min_sum_hessian_in_leaf": real("min_sum_hessian_in_leaf", 5, 100),
            "max_bin": integer("max_bin", 50, 150),
            "learning_rate": real("learning_rate", 0.01, 0.05, log=True),
            "scale_pos_weight": real("scale_pos_weight", 1, 30),
            "colsample_bytree": real("colsample_bytree", 0.2, 0.7),
            "subsample": real("subsample", 0.2, 0.6),
            "reg_alpha": real("reg_alpha", 0, 5),
            "reg_lambda": real("reg_lambda", 0, 5),
        }

    params = {
        "depth": integer("depth", 5, 9),
        "learning_rate": real("learning_rate", 0.01, 0.06, log=True),
        "l2_leaf_reg": real("l2_leaf_reg", 1, 20, log=True),
        "random_strength": real("random_strength", 0, 5),
        "border_count": integer("border_count", 48, 128),
        "scale_pos_weight": real("scale_pos_weight", 1, 20),
        "rsm": real("rsm", 0.5, 1.0),
        "bootstrap_type": choice("bootstrap_type", ["Bayesian", "Bernoulli"]),
        "grow_policy": choice("grow_policy", ["SymmetricTree", "Depthwise"]),
    }
    if params["bootstrap_type"] == "Bayesian":
        params["bagging_temperature"] = real("bagging_temperature", 0, 2)
    else:
        params["subsample"] = real("subsample", 0.5, 1)
    if params["grow_policy"] == "Depthwise":
        params["min_data_in_leaf"] = integer("min_data_in_leaf", 100, 2000, log=True)
    return params


def tune(name, objective, trials, seed):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(lambda trial: objective(suggest_params(name, trial)), n_trials=trials)
    return study.best_params, [
        {"trial": trial.number, "roc_auc": trial.value, "params": trial.params}
        for trial in study.trials
    ]


def fit_model(name, params, X, y, *, estimators, seed, validation=None):
    """Fit a booster, with early stopping when a validation fold is supplied."""
    fit_options = {}
    if name == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            **params, n_estimators=estimators, tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=100 if validation is not None else None,
            random_state=seed, n_jobs=4,
        )
        if validation is not None:
            fit_options = {"eval_set": [validation], "verbose": False}
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier, early_stopping

        model = LGBMClassifier(
            **params, n_estimators=estimators, metric="auc", subsample_freq=1,
            random_state=seed, n_jobs=4, verbosity=-1,
        )
        if validation is not None:
            X_valid, y_valid = validation
            fit_options = {
                "eval_X": X_valid,
                "eval_y": y_valid,
                "callbacks": [early_stopping(100, verbose=False)],
            }
    elif name == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            **params, iterations=estimators, eval_metric="AUC", verbose=False,
            random_seed=seed, thread_count=4, allow_writing_files=False,
        )
        if validation is not None:
            fit_options = {"eval_set": validation, "early_stopping_rounds": 100}
    else:
        raise ValueError(f"Unknown model: {name}")

    return model.fit(X, y, **fit_options)


def score_model_fold(
    name, params, X_train, y_train, X_valid, y_valid, *, max_estimators, seed
):
    model = fit_model(
        name, params, X_train, y_train, estimators=max_estimators, seed=seed,
        validation=(X_valid, y_valid),
    )
    if name == "xgboost":
        iterations = model.best_iteration + 1
    elif name == "lightgbm":
        iterations = model.best_iteration_ or max_estimators
    else:
        iterations = model.tree_count_

    score = roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])
    return float(score), iterations


def tune_ensemble_weights(target, predictions, trials=100, seed=42):
    """Choose blending weights by validation ROC-AUC."""

    def weights_for(xgb_weight, catboost_weight):
        return {
            "lightgbm": 1 - xgb_weight - catboost_weight,
            "xgboost": xgb_weight,
            "catboost": catboost_weight,
        }

    def objective(trial):
        xgb_weight = trial.suggest_float("xgb_w", 0, 1)
        catboost_weight = trial.suggest_float("cb_w", 0, 1 - xgb_weight)
        weights = weights_for(xgb_weight, catboost_weight)
        scores = sum(predictions[name] * weight for name, weight in weights.items())
        return roc_auc_score(target, scores)

    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        study.optimize(objective, n_trials=trials)
    finally:
        optuna.logging.set_verbosity(previous_verbosity)
    weights = weights_for(study.best_params["xgb_w"], study.best_params["cb_w"])
    return weights, study.best_value
