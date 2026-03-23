import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

class RegimePCA:
    """
    Applies Principal Component Analysis (PCA) to condense highly correlated
    variables into a "Unified Regime Indicator" (Factor Index).
    """
    def __init__(self, n_components=1):
        """
        n_components: Number of principal components to keep.
                      Defaults to 1 for the Unified Regime Indicator.
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.loadings = None

    def fit_transform(self, z_scores_df):
        """
        Fits the PCA model to the standardized data and transforms it.

        Returns a DataFrame containing the Unified Factor Index.
        """
        # PCA requires no NaNs
        df_clean = z_scores_df.dropna()

        # Fit and transform
        components = self.pca.fit_transform(df_clean)

        # Store loadings (how much each original feature contributes to the principal components)
        self.loadings = pd.DataFrame(
            self.pca.components_.T,
            index=df_clean.columns,
            columns=[f'PC{i+1}' for i in range(self.n_components)]
        )

        # Create output DataFrame
        factor_index_df = pd.DataFrame(
            components,
            index=df_clean.index,
            columns=[f'Unified_Factor_{i+1}' for i in range(self.n_components)]
        )

        return factor_index_df

    def get_explained_variance(self):
        """
        Returns the percentage of variance explained by each selected component.
        """
        if hasattr(self.pca, 'explained_variance_ratio_'):
            return self.pca.explained_variance_ratio_
        return None

if __name__ == "__main__":
    from data_loader import DataLoader
    from features import FeatureEngineer

    # Quick test
    try:
        df = pd.read_csv("data/sample_market_data.csv", index_col=0, parse_dates=True)
        engineer = FeatureEngineer(df)
        z_scores = engineer.prepare_pca_inputs()

        pca_model = RegimePCA(n_components=1)
        factor_index = pca_model.fit_transform(z_scores)

        print("Explained Variance Ratio:", pca_model.get_explained_variance())
        print("\nFeature Loadings (PC1):")
        print(pca_model.loadings)

        print("\nUnified Factor Index Head:")
        print(factor_index.head())

        # Save for next steps
        factor_index.to_csv("data/unified_factor_index.csv")
    except FileNotFoundError:
        print("Run data_loader.py first to generate sample_market_data.csv")
