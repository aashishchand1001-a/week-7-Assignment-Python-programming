"""
PulseCare Health Systems - Lesson 7 Visual Health Report
Author : Aashish Chand
Course : CSE 315 Data Warehousing and Data Mining

What this script does
---------------------
1. Loads the 60,000-record patient monitoring dataset.
2. Cleans the columns it needs (names, numbers, alert labels).
3. Task 3: box plot of Systolic Blood Pressure by Predicted Disease, with outliers highlighted.
4. Task 4a: scatter plot of Systolic vs Diastolic Blood Pressure, coloured by Blood Pressure Alert.
5. Task 4b: grouped bar plot of average Heart Rate by Predicted Disease, split by Heart Rate Alert.

How to run
----------
Put the CSV in the same folder as this file, then run:  python pulsecare_visual_report.py
The charts are saved as PNG files in a folder called "figures".
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---- Settings you may need to change -------------------------------------------------------
DATA_FILE = "Synthetic_patient-HealthCare-Monitoring_dataset.csv"
OUTPUT_DIR = Path("figures")

DISEASE = "Predicted Disease"
SBP = "Systolic Blood Pressure (mmHg)"
DBP = "Diastolic Blood Pressure (mmHg)"
BP_ALERT = "Blood Pressure Alert"
HEART_RATE = "Heart Rate (bpm)"
HR_ALERT = "Heart Rate Alert"

NEEDED_COLUMNS = [DISEASE, SBP, DBP, BP_ALERT, HEART_RATE, HR_ALERT]
ALERT_COLOURS = {"NORMAL": "#2a9d8f", "ABNORMAL": "#e63946"}  # green = fine, red = warning

sns.set_theme(style="whitegrid", context="notebook")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data(path):
    """Read the CSV file and strip stray spaces from the column names."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def check_columns(df, needed):
    """Stop early with a clear message if a column I need is missing."""
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"These columns are not in the file: {missing}\nColumns found: {list(df.columns)}")


def clean_data(df):
    """Keep only the needed columns, fix types, tidy the labels and drop unusable rows."""
    df = df[NEEDED_COLUMNS].copy()

    # Numbers: anything that cannot be read as a number becomes NaN.
    for col in (SBP, DBP, HEART_RATE):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Text labels: remove spaces and use upper case so 'normal ' and 'NORMAL' match.
    for col in (BP_ALERT, HR_ALERT):
        df[col] = df[col].astype(str).str.strip().str.upper()
    df[DISEASE] = df[DISEASE].astype(str).str.strip()

    before = len(df)
    df = df.dropna(subset=[SBP, DBP, HEART_RATE]).reset_index(drop=True)
    print(f"Rows before cleaning: {before:,} | after cleaning: {len(df):,}")
    return df


def iqr_outlier_summary(data, group_col, value_col):
    """Return, for every group, the quartiles, whisker limits and the number of outliers."""
    rows = []
    for name, grp in data.groupby(group_col):
        q1, q3 = grp[value_col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((grp[value_col] < low) | (grp[value_col] > high)).sum())
        rows.append({group_col: name, "Q1": q1, "Q3": q3, "IQR": iqr,
                     "Lower whisker limit": low, "Upper whisker limit": high,
                     "Outliers": n_out, "Records": len(grp)})
    return pd.DataFrame(rows).set_index(group_col)


def plot_box_with_outliers(data, save_path):
    """Box plot of systolic BP by disease. Outliers are drawn as red points and counted in the labels."""
    summary = iqr_outlier_summary(data, DISEASE, SBP)
    order = list(summary.index)
    labels = [f"{d}\n({summary.loc[d, 'Outliers']:,} outliers)" for d in order]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(
        data=data, x=DISEASE, y=SBP, order=order,
        hue=DISEASE, hue_order=order, palette="pastel", legend=False,
        flierprops={"marker": "o", "markerfacecolor": "red", "markeredgecolor": "darkred",
                    "markersize": 4, "alpha": 0.6},
        ax=ax,
    )
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title("Systolic Blood Pressure by Predicted Disease (red dots = outliers)")
    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel("Systolic Blood Pressure (mmHg)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    return summary


def plot_bp_scatter(data, save_path):
    """Scatter plot of SBP (x) against DBP (y), coloured by the Blood Pressure Alert flag."""
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=data, x=SBP, y=DBP, hue=BP_ALERT,
        hue_order=["NORMAL", "ABNORMAL"], palette=ALERT_COLOURS,
        s=12, alpha=0.35, linewidth=0, ax=ax,
    )
    ax.set_title("Systolic vs Diastolic Blood Pressure by Alert Status")
    ax.set_xlabel("Systolic Blood Pressure (mmHg)")
    ax.set_ylabel("Diastolic Blood Pressure (mmHg)")
    ax.legend(title="Blood Pressure Alert", markerscale=2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)


def plot_hr_bar(data, save_path):
    """Grouped bar plot: mean heart rate per disease, split by Heart Rate Alert."""
    order = sorted(data[DISEASE].unique())
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=data, x=DISEASE, y=HEART_RATE, hue="Heart Rate Alert",
        order=order, hue_order=["NORMAL", "ABNORMAL"], palette=ALERT_COLOURS,
        estimator="mean", errorbar=("ci", 95), n_boot=200, ax=ax,
    )
    for container in ax.containers:           # write the mean on top of every bar
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    ax.set_title("Average Heart Rate by Predicted Disease and Heart Rate Alert")
    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel("Average Heart Rate (bpm)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Heart Rate Alert")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)


def main():
    """Run the whole pipeline from loading the file to saving the three charts."""
    raw = load_data(DATA_FILE)
    check_columns(raw, NEEDED_COLUMNS)
    df = clean_data(raw)

    summary = plot_box_with_outliers(df, OUTPUT_DIR / "task3_boxplot_systolic_by_disease.png")
    print("\nOutlier summary (IQR rule):")
    print(summary.round(1))

    plot_bp_scatter(df, OUTPUT_DIR / "task4a_scatter_sbp_vs_dbp.png")
    plot_hr_bar(df, OUTPUT_DIR / "task4b_bar_heart_rate_by_disease.png")

    print(f"\nDone. Charts saved in: {OUTPUT_DIR.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()
