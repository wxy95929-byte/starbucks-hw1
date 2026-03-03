import argparse
import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from preprocess import RANDOM_STATE, TARGET_COL, build_features, build_preprocessor, default_input_values, load_and_feature_engineer

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False

sns.set_theme(style="whitegrid")


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5


def evaluate_regression(model, X_test, y_test, model_name):
    pred = model.predict(X_test)
    return {
        "model": model_name,
        "mae": mean_absolute_error(y_test, pred),
        "rmse": rmse(y_test, pred),
        "r2": r2_score(y_test, pred),
    }


def save_pred_vs_actual(model, X_test, y_test, out_path, title):
    pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(x=y_test, y=pred, alpha=0.25, ax=ax)
    min_v = min(float(y_test.min()), float(pred.min()))
    max_v = max(float(y_test.max()), float(pred.max()))
    ax.plot([min_v, max_v], [min_v, max_v], color="red", linestyle="--")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Smaller sample and lighter grids for quick verification")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "raw", "starbucks_customer_ordering_patterns.csv")
    models_dir = os.path.join(base_dir, "models")
    figures_dir = os.path.join(base_dir, "figures")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df = load_and_feature_engineer(csv_path)
    if args.quick:
        df = df.sample(frac=0.25, random_state=RANDOM_STATE).reset_index(drop=True)

    bundle = build_features(df)
    X = bundle["X"]
    y = bundle["y"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE)

    preprocessor = build_preprocessor(bundle["numeric_cols"], bundle["categorical_cols"])
    cv_folds = 5

    results = []
    best_params = {}
    cv_scores = {}
    warnings = []

    # Linear Regression
    linear_pipe = Pipeline([("prep", preprocessor), ("reg", LinearRegression())])
    linear_pipe.fit(X_train, y_train)
    results.append(evaluate_regression(linear_pipe, X_test, y_test, "LinearRegression"))
    cv_rmse = -cross_val_score(
        linear_pipe,
        X_train,
        y_train,
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    cv_scores["LinearRegression"] = {
        "cv_rmse_mean": float(cv_rmse.mean()),
        "cv_rmse_std": float(cv_rmse.std()),
    }
    save_pred_vs_actual(
        linear_pipe, X_test, y_test, os.path.join(figures_dir, "pred_actual_linear.png"), "Predicted vs Actual - Linear Regression"
    )
    joblib.dump(linear_pipe, os.path.join(models_dir, "linear_regression.pkl"))

    # LASSO with CV
    lasso_pipe = Pipeline([("prep", preprocessor), ("reg", Lasso(max_iter=5000, random_state=RANDOM_STATE))])
    lasso_grid = GridSearchCV(
        estimator=lasso_pipe,
        param_grid={"reg__alpha": [0.001, 0.01, 0.1, 1.0] if not args.quick else [0.01, 0.1]},
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    lasso_grid.fit(X_train, y_train)
    best_lasso = lasso_grid.best_estimator_
    results.append(evaluate_regression(best_lasso, X_test, y_test, "Lasso"))
    best_params["Lasso"] = lasso_grid.best_params_
    cv_rmse = -cross_val_score(
        best_lasso,
        X_train,
        y_train,
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    cv_scores["Lasso"] = {"cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std())}
    save_pred_vs_actual(best_lasso, X_test, y_test, os.path.join(figures_dir, "pred_actual_lasso.png"), "Predicted vs Actual - Lasso")
    joblib.dump(best_lasso, os.path.join(models_dir, "lasso.pkl"))

    # Ridge with CV
    ridge_pipe = Pipeline([("prep", preprocessor), ("reg", Ridge(random_state=RANDOM_STATE))])
    ridge_grid = GridSearchCV(
        estimator=ridge_pipe,
        param_grid={"reg__alpha": [0.01, 0.1, 1.0, 10.0] if not args.quick else [0.1, 1.0]},
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_grid.fit(X_train, y_train)
    best_ridge = ridge_grid.best_estimator_
    results.append(evaluate_regression(best_ridge, X_test, y_test, "Ridge"))
    best_params["Ridge"] = ridge_grid.best_params_
    cv_rmse = -cross_val_score(
        best_ridge,
        X_train,
        y_train,
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    cv_scores["Ridge"] = {"cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std())}
    save_pred_vs_actual(best_ridge, X_test, y_test, os.path.join(figures_dir, "pred_actual_ridge.png"), "Predicted vs Actual - Ridge")
    joblib.dump(best_ridge, os.path.join(models_dir, "ridge.pkl"))

    # CART with CV
    cart_pipe = Pipeline([("prep", preprocessor), ("reg", DecisionTreeRegressor(random_state=RANDOM_STATE))])
    cart_grid = GridSearchCV(
        estimator=cart_pipe,
        param_grid={
            "reg__max_depth": [3, 5, 7, 10] if not args.quick else [3, 7],
            "reg__min_samples_leaf": [5, 10, 20, 50] if not args.quick else [10, 50],
        },
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    cart_grid.fit(X_train, y_train)
    best_cart = cart_grid.best_estimator_
    results.append(evaluate_regression(best_cart, X_test, y_test, "CART"))
    best_params["CART"] = cart_grid.best_params_
    cv_rmse = -cross_val_score(
        best_cart,
        X_train,
        y_train,
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    cv_scores["CART"] = {"cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std())}
    save_pred_vs_actual(best_cart, X_test, y_test, os.path.join(figures_dir, "pred_actual_cart.png"), "Predicted vs Actual - CART")
    joblib.dump(best_cart, os.path.join(models_dir, "cart.pkl"))

    # Random Forest with CV
    rf_pipe = Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))])
    rf_grid = GridSearchCV(
        estimator=rf_pipe,
        param_grid={
            "reg__n_estimators": [100, 200] if not args.quick else [100],
            "reg__max_depth": [5, 8, 12] if not args.quick else [5, 10],
        },
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_
    results.append(evaluate_regression(best_rf, X_test, y_test, "RandomForest"))
    best_params["RandomForest"] = rf_grid.best_params_
    cv_rmse = -cross_val_score(
        best_rf,
        X_train,
        y_train,
        cv=cv_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    cv_scores["RandomForest"] = {"cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std())}
    save_pred_vs_actual(
        best_rf, X_test, y_test, os.path.join(figures_dir, "pred_actual_random_forest.png"), "Predicted vs Actual - Random Forest"
    )
    joblib.dump(best_rf, os.path.join(models_dir, "random_forest.pkl"))

    # LightGBM with CV
    if HAS_LIGHTGBM:
        lgbm_pipe = Pipeline(
            [
                ("prep", preprocessor),
                ("reg", lgb.LGBMRegressor(random_state=RANDOM_STATE, objective="regression", verbose=-1)),
            ]
        )
        lgbm_grid = GridSearchCV(
            estimator=lgbm_pipe,
            param_grid={
                "reg__n_estimators": [100, 200] if not args.quick else [100],
                "reg__max_depth": [3, 5, 7] if not args.quick else [3, 5],
                "reg__learning_rate": [0.01, 0.05, 0.1] if not args.quick else [0.05, 0.1],
            },
            cv=cv_folds,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        lgbm_grid.fit(X_train, y_train)
        best_lgbm = lgbm_grid.best_estimator_
        results.append(evaluate_regression(best_lgbm, X_test, y_test, "LightGBM"))
        best_params["LightGBM"] = lgbm_grid.best_params_
        cv_rmse = -cross_val_score(
            best_lgbm,
            X_train,
            y_train,
            cv=cv_folds,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        cv_scores["LightGBM"] = {"cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std())}
        save_pred_vs_actual(
            best_lgbm, X_test, y_test, os.path.join(figures_dir, "pred_actual_lightgbm.png"), "Predicted vs Actual - LightGBM"
        )
        joblib.dump(best_lgbm, os.path.join(models_dir, "lightgbm.pkl"))
    else:
        warnings.append("LightGBM is not installed, so LightGBM training was skipped.")

    # Save outputs for app
    results_df = pd.DataFrame(results).sort_values("rmse", ascending=True)
    results_df.to_csv(os.path.join(models_dir, "model_results.csv"), index=False)

    with open(os.path.join(models_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    with open(os.path.join(models_dir, "cv_scores.json"), "w", encoding="utf-8") as f:
        json.dump(cv_scores, f, indent=2)

    with open(os.path.join(models_dir, "warnings.json"), "w", encoding="utf-8") as f:
        json.dump(warnings, f, indent=2)

    joblib.dump((X_train, X_test, y_train, y_test), os.path.join(models_dir, "train_test_split.pkl"))
    joblib.dump(default_input_values(X), os.path.join(models_dir, "default_inputs.pkl"))

    # Model comparison chart by RMSE
    plt.figure(figsize=(8, 4))
    sns.barplot(data=results_df, x="model", y="rmse", hue="model", palette="crest", legend=False)
    plt.title("Model Comparison by RMSE (Lower is Better)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "model_rmse_comparison.png"), dpi=160)
    plt.close()

    # Metric table chart
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    table = ax.table(
        cellText=results_df.round(4).values,
        colLabels=results_df.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "model_metrics_table.png"), dpi=160)
    plt.close(fig)

    print("Target:", TARGET_COL)
    print("Saved regression models, 5-fold CV results, and report plots.")
    for msg in warnings:
        print("WARNING:", msg)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
