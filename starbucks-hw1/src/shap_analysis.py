import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

TREE_MODELS = {"CART": "cart.pkl", "RandomForest": "random_forest.pkl", "LightGBM": "lightgbm.pkl"}


def choose_best_tree_model(models_dir, results_path):
    if not os.path.exists(results_path):
        return None, None

    results = pd.read_csv(results_path)
    candidates = results[results["model"].isin(TREE_MODELS.keys())].sort_values("rmse", ascending=True)
    if candidates.empty:
        return None, None

    best_name = candidates.iloc[0]["model"]
    model_file = TREE_MODELS[best_name]
    model_path = os.path.join(models_dir, model_file)
    if not os.path.exists(model_path):
        return None, None
    return best_name, model_path


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    figures_dir = os.path.join(base_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    if not HAS_SHAP:
        raise ImportError("shap is not installed. Install dependencies and rerun shap_analysis.py.")

    best_name, model_path = choose_best_tree_model(models_dir, os.path.join(models_dir, "model_results.csv"))
    if model_path is None:
        raise FileNotFoundError("No trained tree regression model found. Run train_models.py first.")

    model = joblib.load(model_path)
    split_path = os.path.join(models_dir, "train_test_split.pkl")
    if not os.path.exists(split_path):
        raise FileNotFoundError("Missing train_test_split.pkl. Run train_models.py first.")

    X_train, X_test, y_train, y_test = joblib.load(split_path)

    prep = model.named_steps["prep"]
    reg = model.named_steps["reg"]

    X_sample = X_test.sample(min(3000, len(X_test)), random_state=42)
    Xt = prep.transform(X_sample)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()

    feature_names = prep.get_feature_names_out()

    explainer = shap.TreeExplainer(reg)
    shap_values = explainer.shap_values(Xt)

    if isinstance(shap_values, list):
        shap_values_arr = shap_values[0]
    else:
        shap_values_arr = shap_values

    if isinstance(explainer.expected_value, (list, np.ndarray)):
        base_value = explainer.expected_value[0]
    else:
        base_value = explainer.expected_value

    # SHAP Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_arr, Xt, feature_names=feature_names, show=False)
    plt.title("SHAP Summary ({})".format(best_name))
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "shap_summary.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # SHAP Bar plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_arr, Xt, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("SHAP Mean |Value| ({})".format(best_name))
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "shap_bar.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # SHAP Waterfall for one sample
    i = 0
    exp = shap.Explanation(
        values=shap_values_arr[i],
        base_values=base_value,
        data=Xt[i],
        feature_names=feature_names,
    )
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "shap_waterfall_example.png"), dpi=160, bbox_inches="tight")
    plt.close()

    meta = {
        "chosen_model": best_name,
        "model_path": model_path,
        "feature_names": list(feature_names),
    }
    with open(os.path.join(models_dir, "shap_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved SHAP figures using", best_name)


if __name__ == "__main__":
    main()
