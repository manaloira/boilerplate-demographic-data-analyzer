from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

df = pd.read_csv(Path(__file__).with_name("medical_examination.csv"))
bmi = df["weight"] / (df["height"] / 100) ** 2
df["overweight"] = (bmi > 25).astype(int)
for column in ["cholesterol", "gluc"]:
    df[column] = (df[column] > 1).astype(int)


def draw_cat_plot():
    """Compare counts of six indicators by cardiovascular disease status."""
    indicators = ["active", "alco", "cholesterol", "gluc", "overweight", "smoke"]
    data = df.melt(id_vars="cardio", value_vars=indicators)
    grid = sns.catplot(
        data=data, x="variable", hue="value", col="cardio", kind="count",
        order=indicators, height=4.5, aspect=1.45, palette="colorblind"
    )
    grid.set_axis_labels("variable", "total")
    grid.figure.savefig("catplot.png", dpi=150, bbox_inches="tight")
    return grid.figure


def draw_heat_map():
    """Plot correlations after filtering blood pressure and body measurements."""
    keep = df["ap_lo"] <= df["ap_hi"]
    for column in ["height", "weight"]:
        low, high = df[column].quantile([0.025, 0.975])
        keep &= df[column].between(low, high)

    corr = df.loc[keep].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".1f", center=0, cmap="vlag",
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.7}, ax=ax
    )
    fig.tight_layout()
    fig.savefig("heatmap.png", dpi=150)
    return fig


if __name__ == "__main__":
    draw_cat_plot()
    draw_heat_map()
