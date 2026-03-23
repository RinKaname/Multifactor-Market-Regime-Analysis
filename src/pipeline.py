import pandas as pd
import numpy as np
from data_loader import DataLoader
from features import FeatureEngineer
from pca_model import RegimePCA
from regime_model import RegimeDetector, VolatilityModel
from valuation_duration import ValuationDuration

class RegimePipeline:
    """
    End-to-End Orchestrator for The Unified Regime Indicator.
    Chains all the steps:
    1. Data Ingestion
    2. Feature Engineering (Standardization)
    3. Dimensionality Reduction (PCA)
    4. Regime Detection (HMM) & Volatility (GARCH)
    5. Valuation Boundaries & Regime Duration
    """
    def __init__(self, start_date="2010-01-01", data_path=None):
        self.start_date = start_date
        self.data_path = data_path
        self.raw_data = None
        self.z_scores = None
        self.factor_index = None
        self.regimes_df = None
        self.conditional_vol = None

        # Models
        self.pca_model = None
        self.regime_detector = None
        self.vol_model = None
        self.valuation_model = None

    def run(self):
        print("Starting Unified Regime Indicator Pipeline...")

        # Step 1: Data Ingestion
        print("1. Ingesting Data...")
        loader = DataLoader(start_date=self.start_date)
        if self.data_path:
            self.raw_data = loader.load_from_csv(self.data_path)
        else:
            self.raw_data = loader.fetch_all_data()

        # Step 2: Feature Engineering
        print("2. Engineering Features (Z-scores)...")
        engineer = FeatureEngineer(self.raw_data)
        self.z_scores = engineer.prepare_pca_inputs()

        # Step 3: Dimensionality Reduction (PCA)
        print("3. Reducing Dimensionality (PCA)...")
        self.pca_model = RegimePCA(n_components=1)
        self.factor_index = self.pca_model.fit_transform(self.z_scores)

        # Step 4: Regime Detection (HMM) & Volatility (GARCH)
        print("4. Identifying Hidden Market States (HMM)...")
        self.regime_detector = RegimeDetector(n_regimes=4)
        self.regimes_df = self.regime_detector.fit_predict_hmm(self.factor_index)

        print("   Calculating Volatility Clustering (GARCH)...")
        sp500_ret = engineer.df['SP500_Return'].dropna()
        sp500_ret = sp500_ret.reindex(self.factor_index.index).dropna()
        self.vol_model = VolatilityModel()
        self.conditional_vol = self.vol_model.fit_garch(sp500_ret)

        # Combine everything into a single DataFrame for the dashboard
        final_df = self.raw_data.copy()
        final_df = final_df.join(self.regimes_df)
        final_df = final_df.join(self.conditional_vol.rename('GARCH_Volatility'))
        final_df.dropna(subset=['Regime'], inplace=True)

        # Step 5 & 6: Valuation Boundaries & Duration (Done dynamically in UI, but we init the model here)
        print("5. Initializing Valuation & Duration Models...")
        self.valuation_model = ValuationDuration(self.regime_detector.transition_matrix)

        print("Pipeline Execution Complete!")
        return final_df

if __name__ == "__main__":
    pipeline = RegimePipeline()
    results = pipeline.run()
    print("\nFinal Output Preview:")
    print(results[['SP500', 'Unified_Factor_1', 'Regime', 'GARCH_Volatility']].tail())
