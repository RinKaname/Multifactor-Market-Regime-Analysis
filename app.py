import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from pipeline import RegimePipeline
from valuation_duration import ValuationDuration

st.set_page_config(layout="wide", page_title="The Architect’s Guide: Unified Regime Indicator")

@st.cache_data
def load_and_process_data(start_date):
    """Caches the pipeline execution so we don't fetch/train on every UI refresh."""
    pipeline = RegimePipeline(start_date=start_date)
    final_df = pipeline.run()

    # Store models for the UI
    models = {
        'pca': pipeline.pca_model,
        'detector': pipeline.regime_detector,
        'valuation': pipeline.valuation_model
    }

    return final_df, models

st.title("The Architect’s Guide to the Unified Regime Indicator")
st.markdown("From Raw Data to Market Signal - An implementation of a regime-aware asset allocation framework.")

with st.sidebar:
    st.header("Pipeline Configuration")
    start_date = st.date_input("Start Date", pd.to_datetime("2010-01-01"))

    if st.button("Run Pipeline / Refresh Data"):
        st.cache_data.clear()

try:
    with st.spinner("Fetching data and running HMM/GARCH models..."):
        df, models = load_and_process_data(start_date.strftime("%Y-%m-%d"))

    st.success("Pipeline executed successfully!")

    # Overview
    st.header("1. The Unified Factor Index & Market Regimes")
    st.markdown("""
    By applying PCA to a universe of macroeconomic indicators, we produce a Unified Regime Indicator.
    A Hidden Markov Model (HMM) then categorizes this index into four market states.
    """)

    # Plotting the Factor Index with Regime Colors
    fig, ax = plt.subplots(figsize=(14, 6))

    # Define a color map for the 4 regimes
    colors = {
        'Goldilocks': 'green',
        'Reflation': 'orange',
        'Stagflation': 'red',
        'Deflation': 'blue'
    }

    # Scatter plot for the index colored by regime
    ax.plot(df.index, df['Unified_Factor_1'], color='gray', alpha=0.5, label='Unified Factor Index')

    for regime, color in colors.items():
        subset = df[df['Regime'] == regime]
        ax.scatter(subset.index, subset['Unified_Factor_1'], color=color, label=regime, s=10)

    ax.set_title("Unified Regime Indicator (PCA) with HMM Regimes")
    ax.legend(loc="upper left")
    st.pyplot(fig)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("2. Volatility Clustering (GARCH(1,1))")
        st.markdown("Distinguishing between a **Structural Shift** (Regime) and a **Temporary Spike**.")
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.plot(df.index, df['GARCH_Volatility'], color='purple')
        ax2.set_title("Conditional Volatility (S&P 500)")
        st.pyplot(fig2)

    with col2:
        st.subheader("3. Principal Component Loadings")
        st.markdown("How much each macroeconomic signal contributes to the Unified Factor Index.")
        loadings = models['pca'].loadings.sort_values(by='PC1', ascending=True)
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        sns.barplot(x=loadings['PC1'], y=loadings.index, ax=ax3, palette="viridis")
        ax3.set_title("Feature Loadings (PC1)")
        st.pyplot(fig3)

    st.divider()

    # Valuation & Duration
    st.header("4. Valuation Boundaries & Information Risk")
    st.markdown("Valuations are regime-dependent. A P/E ratio is a function of the prevailing interest rate environment.")

    col3, col4 = st.columns(2)

    # Dynamic inputs for Valuation Boundaries
    with col3:
        st.subheader("Implied Expected Duration")
        st.markdown("Mean Duration of Market States based on the HMM Transition Matrix ($1 / (1 - P_{ii})$):")

        ordered_regimes = [models['detector']._map_regimes_to_quadrants(np.array([i]))[0] for i in range(4)]
        durations = models['valuation'].estimate_regime_duration(ordered_regimes)

        duration_df = pd.DataFrame(list(durations.items()), columns=["Regime", "Duration (Trading Days)"])
        duration_df.set_index("Regime", inplace=True)
        st.table(duration_df)

    with col4:
        st.subheader("Current Valuation (Implied P/E)")
        latest_tbond = df['10Y_Yield'].iloc[-1]
        latest_tbill = df['2Y_Yield'].iloc[-1]

        implied_pe = models['valuation'].calculate_implied_pe(latest_tbond, latest_tbill)

        st.metric(label="Current 10Y Yield", value=f"{latest_tbond:.2f}%")
        st.metric(label="Current 2Y Yield", value=f"{latest_tbill:.2f}%")
        st.metric(label="Implied 'Fair Value' P/E", value=f"{implied_pe:.2f}x", delta="Based on regression model")

        current_regime = df['Regime'].iloc[-1]
        info_risk = models['valuation'].calculate_information_risk_bands(current_regime)
        st.info(f"**Current State:** {current_regime}. Expected Information Risk (Variance Band): ~{info_risk*100}%")

    # Data Table
    st.header("5. Raw Data & Features")
    st.dataframe(df.tail(100))

except Exception as e:
    st.error(f"An error occurred while running the pipeline: {e}")
