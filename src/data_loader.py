import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr
import numpy as np
import datetime
import warnings

warnings.filterwarnings('ignore')

class DataLoader:
    """
    Handles ingestion of macroeconomic and market data from:
    1. CSV files (manual input)
    2. FRED API (via pandas_datareader)
    3. Yahoo Finance (via yfinance)
    """

    def __init__(self, start_date="2000-01-01", end_date=None):
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.datetime.today().strftime('%Y-%m-%d')

        # Taxonomy of Signals
        self.fred_indicators = {
            'GDP': 'GDPC1',          # Real GDP
            'CPI': 'CPILFESL',       # Core CPI
            '10Y_Yield': 'DGS10',    # 10-Year Treasury Constant Maturity Rate
            '2Y_Yield': 'DGS2',      # 2-Year Treasury Constant Maturity Rate (for slope)
            'HY_Spread': 'BAMLH0A0HYM2' # ICE BofA US High Yield Index Option-Adjusted Spread
        }

        self.yf_indicators = {
            'VIX': '^VIX',           # Volatility Index
            'SP500': '^GSPC',        # S&P 500 for broad market risk
            'Gold': 'GC=F',          # Gold Futures (Defensive)
        }

    def load_from_csv(self, filepath):
        """Load data from a user-provided CSV."""
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        return df

    def fetch_fred_data(self):
        """Fetch macroeconomic indicators from FRED."""
        print("Fetching FRED data...")
        df_list = []
        for name, series_id in self.fred_indicators.items():
            try:
                # Use pandas_datareader for FRED
                series = pdr.DataReader(series_id, 'fred', self.start_date, self.end_date)
                series.columns = [name]
                df_list.append(series)
            except Exception as e:
                print(f"Error fetching {name} from FRED: {e}")

        if df_list:
            fred_df = pd.concat(df_list, axis=1)
            # FRED data has different frequencies (GDP is quarterly, CPI is monthly, Yields are daily)
            # Forward fill to handle mixed frequencies
            fred_df = fred_df.resample('D').ffill()
            return fred_df
        return pd.DataFrame()

    def fetch_yfinance_data(self):
        """Fetch market data from Yahoo Finance."""
        print("Fetching Yahoo Finance data...")
        tickers = list(self.yf_indicators.values())
        try:
            # Download adjusted close prices
            data = yf.download(tickers, start=self.start_date, end=self.end_date, progress=False)['Close']
            if isinstance(data, pd.Series):
                data = data.to_frame()

            # Rename columns to human-readable names
            rename_map = {v: k for k, v in self.yf_indicators.items()}
            data.rename(columns=rename_map, inplace=True)
            return data
        except Exception as e:
            print(f"Error fetching YF data: {e}")
            return pd.DataFrame()

    def fetch_all_data(self):
        """Fetches and merges all on-demand data."""
        fred_data = self.fetch_fred_data()
        yf_data = self.fetch_yfinance_data()

        # Merge on index (Dates)
        combined_df = pd.concat([fred_data, yf_data], axis=1)

        # Drop rows where everything is NaN
        combined_df.dropna(how='all', inplace=True)

        # Forward fill to handle missing days (e.g., weekends, holidays)
        combined_df.ffill(inplace=True)

        # Drop rows that still have NaNs (usually at the beginning of the series)
        combined_df.dropna(inplace=True)

        # Create derived features
        if '10Y_Yield' in combined_df.columns and '2Y_Yield' in combined_df.columns:
            combined_df['Yield_Curve_Slope'] = combined_df['10Y_Yield'] - combined_df['2Y_Yield']

        return combined_df

if __name__ == "__main__":
    loader = DataLoader(start_date="2010-01-01")
    df = loader.fetch_all_data()
    print(df.head())
    print(f"Data shape: {df.shape}")
    df.to_csv("data/sample_market_data.csv")
