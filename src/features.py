import pandas as pd
import numpy as np

class FeatureEngineer:
    """
    Handles feature standardization (Z-scores) to ensure a common scale
    for the PCA dimensionality reduction.
    """

    def __init__(self, df):
        """
        Initialize with a pandas DataFrame where index is Date and columns are features.
        """
        self.df = df.copy()

    def calculate_returns(self, columns):
        """
        Convert price levels (like SP500, Gold) into daily percentage returns.
        """
        for col in columns:
            if col in self.df.columns:
                self.df[f'{col}_Return'] = self.df[col].pct_change()
        self.df.dropna(inplace=True)
        return self.df

    def standardize_features(self, columns=None):
        """
        Calculates the Z-score for the given columns.
        z = (x - mu) / sigma

        If columns is None, applies to all columns.
        """
        if columns is None:
            columns = self.df.columns

        standardized_df = pd.DataFrame(index=self.df.index)

        for col in columns:
            if col in self.df.columns:
                mu = self.df[col].mean()
                sigma = self.df[col].std()

                # Z-score calculation
                standardized_df[col] = (self.df[col] - mu) / sigma

        return standardized_df

    def prepare_pca_inputs(self):
        """
        Prepares the clean input matrix for eigenvalue decomposition (PCA).
        This involves converting prices to returns where necessary,
        handling NaNs, and standardizing.
        """
        # Convert index levels to returns (Growth & Market Risk)
        price_cols = ['SP500', 'Gold', 'GDP', 'CPI']
        self.calculate_returns(price_cols)

        # Select columns to standardize (we use returns for price indices, and levels for yields/spreads)
        features_to_use = [col for col in self.df.columns if col not in price_cols]

        # Drop any remaining NaNs
        self.df.dropna(inplace=True)

        # Standardize
        z_scores_df = self.standardize_features(columns=features_to_use)

        return z_scores_df

if __name__ == "__main__":
    # Test feature engineering
    try:
        df = pd.read_csv("data/sample_market_data.csv", index_col=0, parse_dates=True)
        engineer = FeatureEngineer(df)
        z_scores = engineer.prepare_pca_inputs()
        print("Standardized Features (Z-Scores):")
        print(z_scores.head())
    except FileNotFoundError:
        print("Run data_loader.py first to generate sample_market_data.csv")
