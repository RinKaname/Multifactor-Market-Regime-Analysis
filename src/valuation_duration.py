import pandas as pd
import numpy as np
import statsmodels.api as sm

class ValuationDuration:
    """
    Step 5: Valuation Boundaries and Information Risk
    Step 6: Estimating Duration and Regime Fatigue
    """
    def __init__(self, transition_matrix):
        """
        Takes the transition matrix (P_{ij}) from the HMM to compute duration.
        """
        self.transition_matrix = transition_matrix

    def calculate_implied_pe(self, tbond_rate, tbill_rate=None, constant=15):
        """
        Step 5: Valuation Boundaries
        Implied P/E = B0 + B1(T_BondRate) + B2(T_Bond - T_Bill)

        Since we don't have historical PE in this dataset to run an actual regression,
        we use the theoretical relationship:
        - Higher bond rates compress P/E.
        - Steeper yield curve (T_Bond > T_Bill) implies growth, expanding P/E.

        Constant of 15 is used as a historical average P/E.
        """
        if tbill_rate is None:
            # Approximate T_Bill with T_Bond minus a historical spread average of 1%
            tbill_rate = tbond_rate - 1.0

        spread = tbond_rate - tbill_rate

        # Heuristic Betas based on typical market sensitivity
        beta_0 = constant      # Baseline valuation
        beta_1 = -1.5          # Negative relation to yields
        beta_2 = 2.0           # Positive relation to growth/steepness

        implied_pe = beta_0 + (beta_1 * tbond_rate) + (beta_2 * spread)
        return implied_pe

    def estimate_regime_duration(self, regime_names):
        """
        Step 6: Estimating Duration and Regime Fatigue
        Duration = 1 / (1 - P_{ii})

        Returns a dictionary mapping regime names to expected duration in periods (e.g., days).
        """
        durations = {}
        for i, regime in enumerate(regime_names):
            p_ii = self.transition_matrix[i, i]

            if p_ii == 1.0:
                # To prevent division by zero for absorbing states
                duration = np.inf
            else:
                duration = 1 / (1 - p_ii)

            durations[regime] = duration

        return durations

    def calculate_information_risk_bands(self, state, base_vol=0.02, high_vol=0.08):
        """
        Regime-Specific Volatility Bands to manage "Information Risk".
        * Low-Volatility state variance ~2%
        * High-Volatility state variance ~8%
        """
        if state in ['Deflation', 'Stagflation']:
            return high_vol
        else:
            return base_vol


if __name__ == "__main__":
    from regime_model import RegimeDetector

    try:
        factor_index = pd.read_csv("data/unified_factor_index.csv", index_col=0, parse_dates=True)
        raw_data = pd.read_csv("data/sample_market_data.csv", index_col=0, parse_dates=True)

        detector = RegimeDetector(n_regimes=4)
        regimes_df = detector.fit_predict_hmm(factor_index)

        val_dur = ValuationDuration(detector.transition_matrix)

        # Test 1: Implied P/E
        tbond = raw_data['10Y_Yield'].iloc[-1]
        tbill = raw_data['2Y_Yield'].iloc[-1]
        implied_pe = val_dur.calculate_implied_pe(tbond, tbill)

        print(f"Current 10Y Yield: {tbond:.2f}%, 2Y Yield: {tbill:.2f}%")
        print(f"Implied P/E: {implied_pe:.2f}x")

        # Test 2: Duration
        # In HMM, states are ordered 0, 1, 2, 3.
        # We need the ordered names from our mapping to correctly map durations to names.
        # We can extract the mapped name of each state center.
        ordered_regime_names = [detector._map_regimes_to_quadrants(np.array([i]))[0] for i in range(4)]
        durations = val_dur.estimate_regime_duration(ordered_regime_names)

        print("\nExpected Regime Durations (in trading days):")
        for regime, duration in durations.items():
            print(f"{regime}: {duration:.2f} days")

    except FileNotFoundError:
        print("Run earlier scripts to generate required CSV data.")