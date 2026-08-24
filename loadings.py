from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import statsmodels.api as sm

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=".*date_parser.*",
)

BASE_DIR = Path(__file__).resolve().parent
FUNDS_FILE = BASE_DIR / "funds.csv"
FUND_RETURNS_FILE = BASE_DIR / "fund_returns.csv"
LOADINGS_FILE = BASE_DIR / "loadings.csv"
CACHE_DIR = BASE_DIR / "cache"

FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "WML"]
COEFFICIENT_COLUMNS = ["alpha", *FACTOR_COLUMNS]
T_STAT_COLUMNS = [f"{column}_t" for column in COEFFICIENT_COLUMNS]
RESIDUAL_STDDEV_COLUMN = "residual_stddev"
MIN_YEARLY_OBS = 125
START = "1900-01-01"

DATASETS = {
    "FF5": "Developed_5_Factors_Daily",
    "WML": "Developed_Mom_Factor_Daily",
}


def factor_cache_path(dataset: str) -> Path:
    return CACHE_DIR / f"{dataset}.csv"


def read_famafrench_dataset(dataset: str) -> pd.DataFrame:
    path = factor_cache_path(dataset)
    if path.exists():
        return pd.read_csv(path, parse_dates=["Date"], index_col="Date")

    data = web.DataReader(dataset, "famafrench", start=START)[0] / 100.0
    if hasattr(data.index, "to_timestamp"):
        data.index = data.index.to_timestamp()

    data.index = pd.to_datetime(data.index).normalize()
    data.index.name = "Date"
    CACHE_DIR.mkdir(exist_ok=True)
    data.to_csv(path, float_format="%.10f")
    return data


def download_factors() -> pd.DataFrame:
    ff5 = read_famafrench_dataset(DATASETS["FF5"])
    momentum = read_famafrench_dataset(DATASETS["WML"])
    momentum = momentum.rename(columns={momentum.columns[0]: "WML"})
    return ff5.join(momentum[["WML"]], how="inner").sort_index()


def load_funds(path: Path) -> pd.DataFrame:
    funds = pd.read_csv(path, dtype={"TICKER": "string"})
    required = {"COMPANY", "NAME", "TICKER"}
    missing = required - set(funds.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required column(s): {', '.join(sorted(missing))}"
        )

    funds = funds[["COMPANY", "NAME", "TICKER"]].copy()
    funds["TICKER"] = funds["TICKER"].str.strip()
    if funds["TICKER"].isna().any() or (funds["TICKER"] == "").any():
        raise ValueError(f"{path.name} contains a blank TICKER")
    if funds["TICKER"].duplicated().any():
        duplicates = funds.loc[funds["TICKER"].duplicated(), "TICKER"].tolist()
        raise ValueError(f"{path.name} contains duplicate ticker(s): {duplicates}")
    return funds


def load_fund_returns(path: Path) -> pd.DataFrame:
    returns = pd.read_csv(path)
    required = {"DATE", "TICKER", "TOTAL_RETURN"}
    missing = required - set(returns.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required column(s): {', '.join(sorted(missing))}"
        )

    returns = returns[["DATE", "TICKER", "TOTAL_RETURN"]].copy()
    returns["DATE"] = pd.to_datetime(returns["DATE"], errors="coerce")
    returns["TICKER"] = returns["TICKER"].astype("string").str.strip()
    returns["TOTAL_RETURN"] = pd.to_numeric(
        returns["TOTAL_RETURN"], errors="coerce"
    )
    returns = returns.dropna(subset=["DATE", "TICKER", "TOTAL_RETURN"])
    returns["DATE"] = returns["DATE"].dt.normalize()

    duplicates = returns.duplicated(subset=["DATE", "TICKER"], keep=False)
    if duplicates.any():
        raise ValueError(
            f"{path.name} contains duplicate DATE/TICKER observations"
        )

    return returns.sort_values(["TICKER", "DATE"]).set_index("DATE")


def prepare_regression_data(
    factors: pd.DataFrame,
    fund_returns: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    ticker_returns = fund_returns.loc[
        fund_returns["TICKER"] == ticker, ["TOTAL_RETURN"]
    ]
    if ticker_returns.empty:
        raise ValueError(f"No returns found for {ticker}")

    data = factors.join(ticker_returns, how="inner")
    data["EXCESS_RETURN"] = data["TOTAL_RETURN"] - data["RF"]
    data = data[["EXCESS_RETURN", *FACTOR_COLUMNS]].dropna()
    if data.empty:
        raise ValueError(f"No overlapping fund and factor returns found for {ticker}")
    return data


def run_factor_regression(data: pd.DataFrame) -> pd.Series:
    model = sm.OLS(
        data["EXCESS_RETURN"],
        sm.add_constant(data[FACTOR_COLUMNS], has_constant="add"),
    ).fit()

    result = {"alpha": model.params["const"]}
    result.update({factor: model.params[factor] for factor in FACTOR_COLUMNS})
    result.update({"alpha_t": model.tvalues["const"]})
    result.update(
        {f"{factor}_t": model.tvalues[factor] for factor in FACTOR_COLUMNS}
    )
    result["r2"] = model.rsquared
    result["nobs"] = int(model.nobs)
    result[RESIDUAL_STDDEV_COLUMN] = model.resid.std(ddof=1)
    return pd.Series(result)


def cosine_similarity(a: pd.Series, b: pd.Series) -> float:
    a_values = a.to_numpy(dtype="float64")
    b_values = b.to_numpy(dtype="float64")
    denominator = np.linalg.norm(a_values) * np.linalg.norm(b_values)
    if denominator == 0.0:
        return np.nan
    return float(np.dot(a_values, b_values) / denominator)


def average_subsample_cosine_similarity(
    data: pd.DataFrame,
    full_sample_loadings: pd.Series,
) -> float:
    similarities = []
    for _, yearly_data in data.groupby(data.index.year):
        if len(yearly_data) < MIN_YEARLY_OBS:
            continue
        yearly_loadings = run_factor_regression(yearly_data)
        similarities.append(
            cosine_similarity(
                yearly_loadings[FACTOR_COLUMNS],
                full_sample_loadings[FACTOR_COLUMNS],
            )
        )

    if not similarities:
        return np.nan
    return float(np.nanmean(similarities))


def calculate_fund_loadings(
    funds: pd.DataFrame,
    fund_returns: pd.DataFrame,
    factors: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for fund in funds.itertuples(index=False):
        data = prepare_regression_data(factors, fund_returns, fund.TICKER)
        full_sample = run_factor_regression(data)

        row = {
            "COMPANY": fund.COMPANY,
            "NAME": fund.NAME,
            "TICKER": fund.TICKER,
        }
        row.update(full_sample.to_dict())
        row["subsample_cosine_similarity"] = average_subsample_cosine_similarity(
            data,
            full_sample,
        )
        rows.append(row)

    column_order = [
        "COMPANY",
        "NAME",
        "TICKER",
        *COEFFICIENT_COLUMNS,
        "r2",
        "nobs",
        RESIDUAL_STDDEV_COLUMN,
        "subsample_cosine_similarity",
        *T_STAT_COLUMNS,
    ]
    loadings = pd.DataFrame(rows, columns=column_order)
    loadings["nobs"] = loadings["nobs"].astype("int64")
    return loadings


def main() -> None:
    funds = load_funds(FUNDS_FILE)
    fund_returns = load_fund_returns(FUND_RETURNS_FILE)
    factors = download_factors().dropna(subset=["RF", *FACTOR_COLUMNS])

    missing_tickers = sorted(
        set(funds["TICKER"]) - set(fund_returns["TICKER"].dropna())
    )
    if missing_tickers:
        raise ValueError(
            "No fund returns found for ticker(s): " + ", ".join(missing_tickers)
        )

    loadings = calculate_fund_loadings(funds, fund_returns, factors)
    loadings.to_csv(LOADINGS_FILE, index=False, float_format="%.10f")

    print(loadings.to_string(index=False))
    print(f"\nWrote {len(loadings)} fund rows to {LOADINGS_FILE.name}.")


if __name__ == "__main__":
    main()
