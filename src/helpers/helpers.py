import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import seaborn as sns
import warnings

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="seaborn"
)



def plot_numerical_distributions(df, hue = None):
    # Select numerical columns
    num_cols = df.select_dtypes(include=np.number).columns

    # Calculate subplot dimensions
    n_cols = 2
    n_rows = math.ceil(len(num_cols) / n_cols)

    # Create subplots
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(14, 5 * n_rows)
    )

    # Flatten axes for easy iteration
    axes = np.array(axes).flatten()

    # Plot histograms with KDE
    for i, col in enumerate(num_cols):
        sns.histplot(
            data=df,
            x=col,
            kde=True,
            ax=axes[i],
            bins=30,
            hue= hue
        )

        axes[i].set_title(f"Distribution of {col}")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Frequency")

    # Remove unused subplots
    for j in range(len(num_cols), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()


def handle_outliers(
    df,
    columns,
    method="zscore",
    threshold=3,
    factor=1.5,
    remove=True
):
    df = df.copy()

    # Allow passing a single column
    if isinstance(columns, str):
        columns = [columns]

    # Validate method
    if method not in ["zscore", "boxplot"]:
        raise ValueError("Method must be 'zscore' or 'boxplot'")

    # Store outlier masks
    outlier_masks = {}

    for col in columns:

        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame")

        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Column '{col}' must be numerical")

        # Ignore NaN and infinite values during detection
        series = df[col].replace([np.inf, -np.inf], np.nan)

        if method == "zscore":

            mean = series.mean()
            std = series.std()

            if std == 0 or pd.isna(std):
                mask = pd.Series(False, index=df.index)
            else:
                z_scores = (series - mean) / std
                mask = z_scores.abs() > threshold

        elif method == "boxplot":

            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)

            IQR = Q3 - Q1

            lower_bound = Q1 - factor * IQR
            upper_bound = Q3 + factor * IQR

            mask = (series < lower_bound) | (series > upper_bound)

        outlier_masks[col] = mask.fillna(False)

    # Combine masks across selected columns
    combined_mask = pd.DataFrame(outlier_masks).any(axis=1)

    # Extract outlier rows
    outliers = df.loc[combined_mask].copy()

    # Remove rows containing outliers
    if remove:
        df = df.loc[~combined_mask].copy()

    print(f"Method: {method}")
    print(f"Selected columns: {columns}")
    print(f"Detected outlier rows: {combined_mask.sum()}")
    print(f"Remaining rows: {len(df)}")

    return df


def data_cleaner(df):
    # removing cols
    cols_to_remove = ["Cement silo" , "RHR, h", "Production, t"]
    df.drop(columns = cols_to_remove , inplace = True)

    #creating another col for types
    df["cement type"] = np.select(
    [
        df["Clinker (wet), %"] > 80,
        df["Clinker (wet), %"] < 60
    ],
    [
        "OPC",
        "Tashtiibat"
    ],
    default="Poz"
    )

    #dropping Na
    df.dropna(subset="R45, %", inplace= True)

    #dropping illogical vals
    df = df[
    df["Gypsum (wet), %"] <= 10
    ]

    df = df[
        df["Prod.rate, t/h"] < 175
    ]

    #handle outliers
    df = handle_outliers(df = df , 
                columns= ["Main Drive SEEC, kWh/t cem" , "Prod.rate, t/h", "Fineness blaine", "SEEC, kWh/t cem"],
                method = "boxplot"
                )
    return df
