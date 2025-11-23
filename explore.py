# step1_explore.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

DATA_PATH = DATA_PATH = "./creditcard.csv/creditcard.csv"
   # adjust only if your filename/path differs
OUT_DIR = "eda_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    # 1) load
    df = pd.read_csv(DATA_PATH)
    print("Loaded file:", DATA_PATH)
    print("Shape:", df.shape)
    print("\nColumns:\n", df.columns.tolist())

    # 2) top rows
    print("\n--- Head (5) ---")
    print(df.head().to_string(index=False))

    # 3) dtypes & missing
    print("\n--- Info & Missing values ---")
    print(df.info())
    missing = df.isnull().sum()
    print("\nMissing values per column:\n", missing[missing>0] if missing.sum()>0 else "No missing values")

    # 4) class distribution (target column commonly named 'Class')
    target_col = "Class" if "Class" in df.columns else df.columns[-1]
    class_counts = df[target_col].value_counts()
    print(f"\nTarget column used: '{target_col}'")
    print("Class counts:\n", class_counts.to_dict())
    print("Fraud ratio (fraud / total): {:.6f}".format(class_counts.get(1,0)/len(df)))

    # 5) basic statistics
    print("\n--- Describe (numeric) ---")
    print(df.describe().T[['count','mean','std','min','25%','50%','75%','max']].to_string())

    # 6) Correlation with target (top 10)
    corr = df.corr()[target_col].abs().sort_values(ascending=False)
    print("\nTop features correlated with target:\n", corr.head(11).to_string())

    # 7) Save class distribution pie & histogram of Amount
    plt.figure(figsize=(6,5))
    class_counts.plot.pie(autopct="%1.2f%%", ylabel="")
    plt.title("Class distribution")
    pie_path = os.path.join(OUT_DIR, "class_distribution_pie.png")
    plt.savefig(pie_path, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8,5))
    sns.histplot(df['Amount'], bins=60, kde=False)
    plt.title("Amount distribution")
    plt.xlabel("Amount")
    hist_path = os.path.join(OUT_DIR, "amount_histogram.png")
    plt.savefig(hist_path, bbox_inches='tight')
    plt.close()

    # 8) small correlation heatmap for top correlated features (if many columns, pick top 10)
    top_feats = corr.index[1:11].tolist()  # skip target itself at position 0
    sub = df[top_feats + [target_col]].corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(sub, annot=True, fmt=".2f", cmap="vlag", center=0)
    heatmap_path = os.path.join(OUT_DIR, "top_features_correlation.png")
    plt.savefig(heatmap_path, bbox_inches='tight')
    plt.close()

    print("\nSaved plots to:", OUT_DIR)
    print("Saved files:", os.listdir(OUT_DIR))

if __name__ == "__main__":
    main()
