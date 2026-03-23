import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
from arch import arch_model

class RegimeDetector:
    """
    Step 3 & 4: Probabilistic State Identification via Hidden Markov Models (HMM)
    and Volatility clustering via GARCH(1,1).
    """
    def __init__(self, n_regimes=4):
        """
        n_regimes: Institutional investors utilize a dual-axis framework
                   (Growth vs. Inflation) to identify four quadrants.
                   Default is 4.
        """
        self.n_regimes = n_regimes

        # We use Gaussian HMM but conceptually t-distribution is ideal.
        # hmmlearn uses Gaussian.
        self.hmm = GaussianHMM(n_components=self.n_regimes, covariance_type="full", n_iter=1000, random_state=42)

        self.transition_matrix = None
        self.state_means = None
        self.state_vars = None

    def fit_predict_hmm(self, factor_index_df):
        """
        Fits the HMM to the Unified Factor Index and predicts the hidden states.
        """
        # Ensure it's a 2D array for HMM
        X = factor_index_df.values.reshape(-1, 1)

        self.hmm.fit(X)
        states = self.hmm.predict(X)

        self.transition_matrix = self.hmm.transmat_
        self.state_means = self.hmm.means_
        self.state_vars = np.array([np.diag(cov) for cov in self.hmm.covars_])

        # Map the arbitrary state numbers to qualitative regimes
        # based on their means. This is a heuristic approach.
        states_mapped = self._map_regimes_to_quadrants(states)

        results_df = factor_index_df.copy()
        results_df['HMM_State_Raw'] = states
        results_df['Regime'] = states_mapped

        return results_df

    def _map_regimes_to_quadrants(self, states):
        """
        Maps numerical HMM states to: Goldilocks, Reflation, Stagflation, Deflation.
        This heuristic sorts the states by their mean factor values.
        """
        # Sort states by their mean value of the factor index.
        # This assumes the factor index inherently captures the growth/inflation dynamic
        # depending on its loadings (e.g., higher values = more growth/inflation).
        # In a real model, you'd map based on a 2D PCA (Growth Factor, Inflation Factor).

        means = self.state_means.flatten()
        sorted_indices = np.argsort(means)

        # We assume order: Deflation (lowest), Stagflation, Goldilocks, Reflation (highest)
        # This mapping is an approximation.
        mapping = {
            sorted_indices[0]: 'Deflation',
            sorted_indices[1]: 'Stagflation',
            sorted_indices[2]: 'Goldilocks',
            sorted_indices[3]: 'Reflation'
        }

        return np.vectorize(mapping.get)(states)

class VolatilityModel:
    """
    Step 3 (Mechanics): Distinguishes between Structural Shifts vs. Volatility Spikes
    using GARCH(1,1).
    """
    def __init__(self):
        self.model = None
        self.res = None

    def fit_garch(self, returns_series):
        """
        Fits a GARCH(1,1) model to track volatility clustering.
        Returns conditional volatility.
        """
        # arch_model expects scaled returns (e.g., percentages * 100) for better convergence
        returns_scaled = returns_series * 100

        # GARCH(1,1)
        self.model = arch_model(returns_scaled, vol='Garch', p=1, q=1, dist='Normal')
        self.res = self.model.fit(disp='off')

        # Convert back to regular scale
        conditional_volatility = self.res.conditional_volatility / 100

        return conditional_volatility


if __name__ == "__main__":
    # Test
    try:
        factor_index = pd.read_csv("data/unified_factor_index.csv", index_col=0, parse_dates=True)
        raw_data = pd.read_csv("data/sample_market_data.csv", index_col=0, parse_dates=True)

        # Calculate returns for GARCH
        sp500_ret = raw_data['SP500'].pct_change().dropna()

        # 1. Regime Detection
        detector = RegimeDetector(n_regimes=4)
        regimes_df = detector.fit_predict_hmm(factor_index)

        print("HMM Transition Matrix:")
        print(detector.transition_matrix)
        print("\nRegime Counts:")
        print(regimes_df['Regime'].value_counts())

        # 2. Volatility Clustering
        # Align index for GARCH
        sp500_ret = sp500_ret.reindex(factor_index.index).dropna()
        vol_model = VolatilityModel()
        cond_vol = vol_model.fit_garch(sp500_ret)

        print("\nConditional Volatility (GARCH) Head:")
        print(cond_vol.head())

    except FileNotFoundError:
        print("Run pca_model.py first to generate unified_factor_index.csv")
