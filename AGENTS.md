# AGENTS.md — RinKaname/Multifactor-Market-Regime-Analysis

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- Run the Streamlit dashboard using the command 'PYTHONPATH=. streamlit run app.py'.
- The repository implements the 'Unified Regime Indicator', a quantitative finance framework built in Python using libraries like scikit-learn, hmmlearn, arch, yfinance, pandas-datareader, and Streamlit.
- Dependencies are installed via 'pip install -r requirements.txt'.

## Architecture & Project Notes

- The project architecture consists of a modular backend in the 'src/' directory (data loading, PCA, HMM regime detection, valuation) and an end-to-end frontend dashboard.
