import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

st.set_page_config(page_title="Starbucks ML Pipeline", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "starbucks_customer_ordering_patterns.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")


@st.cache_data
def load_raw():
    df = pd.read_csv(DATA_PATH)
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["order_hour"] = pd.to_datetime(df["order_time"], format="%H:%M", errors="coerce").dt.hour
    df["month"] = df["order_date"].dt.month
    df["is_weekend"] = df["day_of_week"].isin(["Sat", "Sun"])
    return df


@st.cache_resource
def load_models():
    model_files = {
        "LinearRegression": "linear_regression.pkl",
        "Lasso": "lasso.pkl",
        "Ridge": "ridge.pkl",
        "CART": "cart.pkl",
        "RandomForest": "random_forest.pkl",
        "LightGBM": "lightgbm.pkl",
    }
    models = {}
    for name, fn in model_files.items():
        path = os.path.join(MODELS_DIR, fn)
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


@st.cache_data
def load_results():
    path = os.path.join(MODELS_DIR, "model_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def load_json_if_exists(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def show_image_if_exists(filename, caption):
    path = os.path.join(FIGURES_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_column_width=True)
    else:
        st.info("Missing figure: {}. Run generation scripts first.".format(filename))


def default_feature_row(df):
    path = os.path.join(MODELS_DIR, "default_inputs.pkl")
    if os.path.exists(path):
        return joblib.load(path)

    feat = df.drop(columns=["customer_id", "order_id", "order_date", "order_time", "store_id", "customer_satisfaction"])
    defaults = {}
    for c in feat.columns:
        if pd.api.types.is_numeric_dtype(feat[c]):
            defaults[c] = float(feat[c].median())
        else:
            defaults[c] = feat[c].mode().iloc[0]
    return defaults


def prepare_input_df(user_values, defaults):
    row = defaults.copy()
    row.update(user_values)
    return pd.DataFrame([row])


def predict_score(model_obj, X_input):
    pred = float(model_obj.predict(X_input)[0])
    return max(1.0, min(5.0, pred))


def shap_waterfall_for_input(tree_model, X_input):
    if not HAS_SHAP:
        return None

    prep = tree_model.named_steps["prep"]
    reg = tree_model.named_steps["reg"]

    Xt = prep.transform(X_input)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()

    feature_names = prep.get_feature_names_out()
    explainer = shap.TreeExplainer(reg)
    shap_values = explainer.shap_values(Xt)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    if isinstance(explainer.expected_value, (list, np.ndarray)):
        base_value = explainer.expected_value[0]
    else:
        base_value = explainer.expected_value

    exp = shap.Explanation(values=shap_values[0], base_values=base_value, data=Xt[0], feature_names=feature_names)

    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp, show=False)
    plt.tight_layout()
    return fig


def main():
    st.title("Starbucks Customer Ordering Patterns - End-to-End ML Pipeline")

    df = load_raw()
    models = load_models()
    results = load_results()
    best_params = load_json_if_exists(os.path.join(MODELS_DIR, "best_params.json"))
    cv_scores = load_json_if_exists(os.path.join(MODELS_DIR, "cv_scores.json"))
    warnings = load_json_if_exists(os.path.join(MODELS_DIR, "warnings.json")) or []

    tabs = st.tabs([
        "Executive Summary",
        "Data Visualization",
        "Model Reports",
        "SHAP & Interactive Prediction",
    ])

    with tabs[0]:
        st.subheader("Executive Summary")
        st.markdown(
            "This project predicts `customer_satisfaction` (1-5) using order, channel, customer profile, and operational features. "
            "The goal is to identify drivers of higher satisfaction and support decision-making for store operations and digital channels."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", "{:,}".format(len(df)))
        c2.metric("Columns", str(df.shape[1]))
        c3.metric("Mean Satisfaction", "{:.2f}".format(df["customer_satisfaction"].mean()))
        c4.metric("Avg Fulfillment (min)", "{:.2f}".format(df["fulfillment_time_min"].mean()))

        st.markdown("**Pipeline**: EDA -> 6 regression models with 5-fold CV -> SHAP explainability -> interactive Streamlit app")
        if warnings:
            for msg in warnings:
                st.warning(msg)
        if not results.empty:
            best = results.sort_values("rmse", ascending=True).iloc[0]
            st.success("Best model: {} | RMSE={:.3f} | MAE={:.3f} | R²={:.3f}".format(best["model"], best["rmse"], best["mae"], best["r2"]))

    with tabs[1]:
        
        st.header("📊 Part 1: Descriptive Analytics")
        
        # 1.1 Dataset Introduction - 使用 st.expander 节省空间或直接展示
        with st.container():
            st.subheader("1.1 Dataset Introduction")
            col_intro1, col_intro2 = st.columns([2, 1])
            with col_intro1:
                st.markdown("""
                This dataset captures **100,000 customer records** to predict satisfaction levels on a scale of 1-5. 
                By understanding these ordering patterns, Starbucks can pinpoint operational friction and 
                enhance the customer journey across all touchpoints.
                """)
            with col_intro2:
                st.markdown("""
                - **Numerical:** `total_spend`, `fulfillment_time`
                - **Categorical:** `order_channel`, `region`
                """)
        st.divider()

        # 1.2 Target Distribution
        st.subheader("1.2 Target Variable Distribution")
        show_image_if_exists("01_target_distribution.png", "Figure 1: Customer Satisfaction Distribution")
        st.info("""
        **Analysis:** The target shows a **bimodal distribution** with peaks at 4.0 and 5.0[cite: 569]. 
        It is **negatively skewed**, suggesting high overall satisfaction, though a smaller 
        dissatisfied segment exists at 1.0[cite: 570].
        """)
        st.divider()

        # 1.3 Feature Distributions and Relationships - 使用两列并行展示，更显专业
        st.subheader("1.3 Feature Insights & Relationships")
        
        # 第一组：渠道与时间
        c1, c2 = st.columns(2)
        with c1:
            show_image_if_exists("02_satisfaction_by_channel.png", "Satisfaction by Channel")
            st.caption("**Insight:** Mobile App and Kiosk channels provide more consistent satisfaction than Drive-Thru[cite: 585].")
        with c2:
            show_image_if_exists("03_satisfaction_vs_fulfillment.png", "Satisfaction vs Time")
            st.caption("**Insight:** A negative correlation exists: as fulfillment time grows, satisfaction drops[cite: 611].")
        
        st.write("---") # 微型分割线

        # 第二组：会员与趋势
        c3, c4 = st.columns(2)
        with c3:
            show_image_if_exists("04_satisfaction_by_rewards.png", "Rewards Membership Impact")
            st.caption("**Insight:** Rewards members have a significantly higher density of 5-star ratings[cite: 626].")
        with c4:
            show_image_if_exists("05_satisfaction_hourly_trend.png", "Hourly Trend Analysis")
            st.caption("**Insight:** Satisfaction is largely stable but dips noticeably during early morning hours (3-4 AM)[cite: 644].")
        
        st.divider()

        # 1.4 Correlation Heatmap
        st.subheader("1.4 Feature Correlation Analysis")
        # 将热图放在中间，缩小宽度
        _, col_heat, _ = st.columns([0.2, 1, 0.2])
        with col_heat:
            show_image_if_exists("06_correlation_heatmap.png", "Feature Correlation Matrix")
            st.warning("""
            **Multicollinearity Alert:** A strong correlation of **0.90** exists between `cart_size` and `total_spend`[cite: 711]. 
            This justifies the use of **Lasso Regression**, which handles multicollinearity by performing automatic feature selection[cite: 712].
            """)

    with tabs[2]:
        st.header("📈 Part 2: Model Performance Reports")
        
        if results.empty:
            st.warning("No model results found. Run training scripts first.")
        else:
            # 突出显示冠军模型
            best_model = results.sort_values("rmse").iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("🏆 Best Model", best_model["model"])
            c2.metric("📉 Minimum RMSE", "{:.4f}".format(best_model["rmse"]))
            c3.metric("📊 Max R² Score", "{:.4f}".format(best_model["r2"]))
            
            st.divider()
            
            col_table, col_viz = st.columns([1, 1.2])
            with col_table:
                st.subheader("Model Comparison Table")
                st.dataframe(results.sort_values("rmse"), use_container_width=True)
                st.info("""
                **Observation:** Linear models (Lasso/Ridge) perform remarkably well, 
                suggesting that the relationships in this dataset are largely linear.
                """)
            
            with col_viz:
                st.subheader("RMSE Comparison Plot")
                show_image_if_exists("model_rmse_comparison.png", "Model Error Comparison")

        st.divider()

        # 预测值 vs 真实值（使用 Grid 布局）
        st.subheader("🔍 Predicted vs. Actual Analysis")
        st.write("These plots help visualize where the models struggle (e.g., underestimating high scores).")
        
        # 将 6 张图分成 3 列展示
        p_cols = st.columns(3)
        plot_files = [
            ("pred_actual_linear.png", "Linear Regression"),
            ("pred_actual_lasso.png", "Lasso"),
            ("pred_actual_ridge.png", "Ridge"),
            ("pred_actual_cart.png", "CART"),
            ("pred_actual_random_forest.png", "Random Forest"),
            ("pred_actual_lightgbm.png", "LightGBM"),
        ]
        
        for idx, (fn, cap) in enumerate(plot_files):
            with p_cols[idx % 3]:
                show_image_if_exists(fn, cap)

    with tabs[3]:
        st.subheader("SHAP & Interactive Prediction")
        if not HAS_SHAP:
            st.info("`shap` package is not installed in this environment. SHAP visualizations are disabled.")
        col1, col2 = st.columns(2)
        with col1:
            show_image_if_exists("shap_summary.png", "SHAP summary plot")
        with col2:
            show_image_if_exists("shap_bar.png", "SHAP bar plot")

        show_image_if_exists("shap_waterfall_example.png", "Example SHAP waterfall")

        st.markdown("### Custom Input Prediction")
        if not models:
            st.warning("No trained models found. Run training first.")
            return

        defaults = default_feature_row(df)

        model_name = st.selectbox("Choose model", list(models.keys()))

        user_values = {}
        user_values["fulfillment_time_min"] = st.slider("Fulfillment time (min)", 1.0, 12.0, float(defaults.get("fulfillment_time_min", 4.5)), 0.1)
        user_values["total_spend"] = st.slider("Total spend ($)", 3.0, 45.0, float(defaults.get("total_spend", 15.0)), 0.1)
        user_values["cart_size"] = st.slider("Cart size", 1, 10, int(defaults.get("cart_size", 2)))
        user_values["num_customizations"] = st.slider("Number of customizations", 0, 8, int(defaults.get("num_customizations", 1)))
        user_values["order_hour"] = st.slider("Order hour", 0, 23, int(defaults.get("order_hour", 9)))
        user_values["month"] = st.slider("Month", 1, 12, int(defaults.get("month", 6)))

        for col in ["order_channel", "store_location_type", "region", "customer_age_group", "customer_gender", "drink_category", "day_of_week"]:
            options = sorted(df[col].dropna().astype(str).unique().tolist())
            default_val = str(defaults.get(col, options[0]))
            default_idx = options.index(default_val) if default_val in options else 0
            user_values[col] = st.selectbox(col, options, index=default_idx)

        for col in ["is_rewards_member", "has_food_item", "order_ahead", "is_weekend"]:
            user_values[col] = st.selectbox(col, [False, True], index=1 if bool(defaults.get(col, False)) else 0)

        X_input = prepare_input_df(user_values, defaults)
        score = predict_score(models[model_name], X_input)
        st.success("Predicted customer satisfaction ({}) = {:.3f} / 5".format(model_name, score))

        st.markdown("### SHAP Waterfall for Current Input")
        tree_model = None
        if model_name in ["CART", "RandomForest", "LightGBM"]:
            tree_model = models[model_name]
        elif "LightGBM" in models:
            tree_model = models["LightGBM"]
        elif "RandomForest" in models:
            tree_model = models["RandomForest"]
        elif "CART" in models:
            tree_model = models["CART"]

        if tree_model is None:
            st.info("Train a tree model (CART/RandomForest/LightGBM) to render SHAP waterfall.")
        elif not HAS_SHAP:
            st.info("Install `shap` to render input-level waterfall explanations.")
        else:
            fig = shap_waterfall_for_input(tree_model, X_input)
            if fig is not None:
                st.pyplot(fig)


if __name__ == "__main__":
    main()
