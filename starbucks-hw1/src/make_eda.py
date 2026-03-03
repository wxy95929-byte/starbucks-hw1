import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocess import TARGET_COL, load_and_feature_engineer

sns.set_theme(style="whitegrid")


def save_fig(fig_path: str) -> None:
    plt.tight_layout()
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "raw", "starbucks_customer_ordering_patterns.csv")
    out_dir = os.path.join(base_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)

    df = load_and_feature_engineer(csv_path)

    # 1) Target distribution for regression task
    plt.figure(figsize=(7, 4))
    sns.histplot(df[TARGET_COL], bins=20, kde=True, color="#2a9d8f")
    plt.title("Target Distribution: Customer Satisfaction")
    save_fig(os.path.join(out_dir, "01_target_distribution.png"))

    # 2) Satisfaction by order channel
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x="order_channel", y=TARGET_COL, hue="order_channel", palette="Set2", legend=False)
    plt.title("Customer Satisfaction by Order Channel")
    plt.xticks(rotation=15)
    save_fig(os.path.join(out_dir, "02_satisfaction_by_channel.png"))

    # 3) Satisfaction vs fulfillment time
    plt.figure(figsize=(7, 4))
    sampled = df.sample(min(20000, len(df)), random_state=42)
    sns.scatterplot(data=sampled, x="fulfillment_time_min", y=TARGET_COL, alpha=0.2, color="#457b9d")
    sns.regplot(data=sampled, x="fulfillment_time_min", y=TARGET_COL, scatter=False, color="#e63946")
    plt.title("Satisfaction vs Fulfillment Time")
    save_fig(os.path.join(out_dir, "03_satisfaction_vs_fulfillment.png"))

    # 4) Satisfaction by rewards membership
    plt.figure(figsize=(6, 4))
    sns.violinplot(data=df, x="is_rewards_member", y=TARGET_COL, hue="is_rewards_member", palette="coolwarm", legend=False)
    plt.title("Satisfaction by Rewards Membership")
    save_fig(os.path.join(out_dir, "04_satisfaction_by_rewards.png"))

    # 5) Average satisfaction by order hour
    hourly = df.groupby("order_hour", as_index=False)[TARGET_COL].mean()
    plt.figure(figsize=(8, 4))
    sns.lineplot(data=hourly, x="order_hour", y=TARGET_COL, marker="o", color="#264653")
    plt.title("Average Satisfaction by Order Hour")
    plt.ylabel("Average Satisfaction")
    save_fig(os.path.join(out_dir, "05_satisfaction_hourly_trend.png"))

    # 6) Correlation heatmap
    corr_cols = [
        "cart_size",
        "num_customizations",
        "total_spend",
        "fulfillment_time_min",
        "order_hour",
        "month",
        TARGET_COL,
    ]
    corr_df = df[corr_cols].corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("Correlation Heatmap")
    save_fig(os.path.join(out_dir, "06_correlation_heatmap.png"))

    print("Saved EDA figures to:", out_dir)


if __name__ == "__main__":
    main()
