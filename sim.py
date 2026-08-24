from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from loadings import (
    FACTOR_COLUMNS,
    FUND_RETURNS_FILE,
    RESIDUAL_STDDEV_COLUMN,
    load_fund_returns,
    read_famafrench_dataset,
)


BASE_DIR = Path(__file__).resolve().parent
LOADINGS_FILE = BASE_DIR / "loadings.csv"
SIMULATION_FILE = BASE_DIR / "QMNIX_sim.csv"
PLOT_FILE = BASE_DIR / "QMNIX_sim.png"

TICKER = "QMNIX"
ALPHA = 0.0
US_FF5_DATASET = "F-F_Research_Data_5_Factors_2x3_daily"
US_MOMENTUM_DATASET = "F-F_Momentum_Factor_daily"
SIMULATION_COLUMN = "QMNIX_SIM_EXCESS_RETURN"
REAL_QMNIX_COLUMN = "QMNIX_REAL_EXCESS_RETURN"
BENCHMARK_COLUMN = "Mkt-RF"
TRADING_DAYS_PER_YEAR = 252
RANDOM_SEED = 0


def load_qmnix_loadings(path: Path = LOADINGS_FILE) -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run `python loadings.py` before `python sim.py`."
        )

    loadings = pd.read_csv(path, dtype={"TICKER": "string"})
    required = {"TICKER", *FACTOR_COLUMNS, RESIDUAL_STDDEV_COLUMN}
    missing = required - set(loadings.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required column(s): "
            f"{', '.join(sorted(missing))}"
        )

    tickers = loadings["TICKER"].fillna("").str.strip()
    simulation_parameters = [*FACTOR_COLUMNS, RESIDUAL_STDDEV_COLUMN]
    qmnix = loadings.loc[tickers == TICKER, simulation_parameters]
    if len(qmnix) != 1:
        raise ValueError(
            f"{path.name} must contain exactly one {TICKER} row; found {len(qmnix)}"
        )

    coefficients = qmnix.iloc[0].apply(pd.to_numeric, errors="coerce")
    invalid = [
        column
        for column, value in coefficients.items()
        if not np.isfinite(value)
    ]
    if invalid:
        raise ValueError(
            f"{path.name} contains invalid {TICKER} loading(s): "
            f"{', '.join(invalid)}"
        )

    if coefficients[RESIDUAL_STDDEV_COLUMN] < 0.0:
        raise ValueError(
            f"{path.name} contains a negative {TICKER} residual standard deviation"
        )

    coefficients.name = TICKER
    return coefficients.astype("float64")


def load_us_factors() -> pd.DataFrame:
    ff5 = read_famafrench_dataset(US_FF5_DATASET).copy()
    momentum = read_famafrench_dataset(US_MOMENTUM_DATASET).copy()

    ff5.columns = ff5.columns.str.strip()
    momentum.columns = momentum.columns.str.strip()

    missing_ff5 = {"RF", *FACTOR_COLUMNS[:-1]} - set(ff5.columns)
    if missing_ff5:
        raise ValueError(
            f"{US_FF5_DATASET} is missing factor column(s): "
            f"{', '.join(sorted(missing_ff5))}"
        )
    if momentum.shape[1] != 1:
        raise ValueError(
            f"{US_MOMENTUM_DATASET} must contain exactly one return column"
        )

    momentum = momentum.rename(columns={momentum.columns[0]: "WML"})
    factors = ff5[[*FACTOR_COLUMNS[:-1], "RF"]].join(
        momentum[["WML"]], how="inner"
    )
    factors = factors.sort_index().dropna(subset=[*FACTOR_COLUMNS, "RF"])

    if factors.empty:
        raise ValueError("The U.S. factor datasets have no complete overlapping rows")
    if factors.index.has_duplicates:
        raise ValueError("The U.S. factor datasets contain duplicate dates")
    if not np.isfinite(factors.to_numpy(dtype="float64")).all():
        raise ValueError("The U.S. factor matrix contains non-finite returns")

    factors.index = pd.to_datetime(factors.index).normalize()
    factors.index.name = "DATE"
    return factors.astype("float64")


def simulate_excess_returns(
    factors: pd.DataFrame,
    coefficients: pd.Series,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    residual_noise = rng.normal(
        loc=0.0,
        scale=coefficients[RESIDUAL_STDDEV_COLUMN],
        size=len(factors),
    )
    simulated = (
        factors[FACTOR_COLUMNS].dot(coefficients[FACTOR_COLUMNS])
        + ALPHA
        + residual_noise
    )
    output = pd.DataFrame(
        {
            SIMULATION_COLUMN: simulated,
            BENCHMARK_COLUMN: factors[BENCHMARK_COLUMN],
        },
        index=factors.index,
    )
    output.index.name = "DATE"

    invalid_log_returns = output.le(-1.0).any(axis=1)
    if invalid_log_returns.any():
        first_date = output.index[invalid_log_returns][0].date()
        raise ValueError(
            "Cannot compute cumulative log returns because an excess return is "
            f"at or below -100% on {first_date}"
        )
    return output


def load_real_qmnix_excess_returns(factors: pd.DataFrame) -> pd.Series:
    fund_returns = load_fund_returns(FUND_RETURNS_FILE)
    qmnix = fund_returns.loc[
        fund_returns["TICKER"] == TICKER, ["TOTAL_RETURN"]
    ]
    if qmnix.empty:
        raise ValueError(f"No fund returns found for {TICKER}")

    data = factors[["RF"]].join(qmnix, how="inner").dropna()
    if data.empty:
        raise ValueError(f"No overlapping {TICKER} and U.S. risk-free returns found")

    excess_returns = data["TOTAL_RETURN"] - data["RF"]
    if excess_returns.le(-1.0).any():
        first_date = excess_returns.index[excess_returns.le(-1.0)][0].date()
        raise ValueError(
            f"Cannot compute geometric returns because the real {TICKER} excess "
            f"return is at or below -100% on {first_date}"
        )
    excess_returns.name = REAL_QMNIX_COLUMN
    return excess_returns


def calculate_performance_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in returns.columns:
        series = returns[column].dropna()
        if series.empty:
            raise ValueError(f"No returns available for {column}")
        annual_arithmetic_average = series.mean() * TRADING_DAYS_PER_YEAR
        annual_geometric_average = (
            np.exp(np.log1p(series).mean() * TRADING_DAYS_PER_YEAR) - 1.0
        )
        annual_stddev = series.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
        arithmetic_sharpe = (
            annual_arithmetic_average / annual_stddev
            if annual_stddev > 0.0
            else np.nan
        )

        rows.append(
            {
                "Series": column,
                "Annual arithmetic mean": annual_arithmetic_average,
                "Annual geometric mean": annual_geometric_average,
                "Annual stddev": annual_stddev,
                "Arithmetic Sharpe": arithmetic_sharpe,
            }
        )

    return pd.DataFrame(rows).set_index("Series")


def print_performance_statistics(statistics: pd.DataFrame) -> None:
    display = statistics.copy()
    percent_columns = [
        "Annual arithmetic mean",
        "Annual geometric mean",
        "Annual stddev",
    ]
    for column in percent_columns:
        display[column] = display[column].map(lambda value: f"{value:.2%}")
    display["Arithmetic Sharpe"] = display["Arithmetic Sharpe"].map(
        lambda value: f"{value:.3f}"
    )

    print("\nAnnualized performance statistics (252 trading days):")
    print(display.to_string())


def print_return_correlations(returns: pd.DataFrame) -> None:
    common_returns = returns.dropna()
    if len(common_returns) < 2:
        raise ValueError(
            "At least two shared observations are required to calculate correlations"
        )

    correlations = common_returns.corr()
    print(
        "\nDaily excess return correlations "
        f"({common_returns.index.min().date()} through "
        f"{common_returns.index.max().date()}, n={len(common_returns):,}):"
    )
    print(correlations.to_string(float_format=lambda value: f"{value:.3f}"))


def plot_cumulative_log_returns(
    returns: pd.DataFrame,
    path: Path = PLOT_FILE,
) -> None:
    cumulative_log_returns = np.log1p(returns).cumsum()
    cumulative_log_returns = pd.concat(
        [
            pd.DataFrame(
                [[0.0, 0.0]],
                index=[returns.index[0]],
                columns=returns.columns,
            ),
            cumulative_log_returns,
        ]
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        cumulative_log_returns.index,
        cumulative_log_returns[SIMULATION_COLUMN],
        label="QMNIX simulation",
        linewidth=1.5,
    )
    ax.plot(
        cumulative_log_returns.index,
        cumulative_log_returns[BENCHMARK_COLUMN],
        label="Mkt-RF",
        linewidth=1.25,
    )
    ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    ax.set_title("QMNIX Simulation vs. U.S. Market")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative log excess return")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    coefficients = load_qmnix_loadings()
    factors = load_us_factors()
    simulation = simulate_excess_returns(factors, coefficients)

    simulation.to_csv(
        SIMULATION_FILE,
        index=True,
        date_format="%Y-%m-%d",
        float_format="%.10f",
    )
    plot_cumulative_log_returns(simulation)
    real_qmnix = load_real_qmnix_excess_returns(factors)
    report_returns = simulation.join(real_qmnix, how="outer")
    report_returns = report_returns[
        [SIMULATION_COLUMN, REAL_QMNIX_COLUMN, BENCHMARK_COLUMN]
    ]
    statistics = calculate_performance_statistics(report_returns)

    print(
        f"Wrote {len(simulation):,} daily observations from "
        f"{simulation.index.min().date()} through {simulation.index.max().date()} "
        f"to {SIMULATION_FILE.name}."
    )
    print(f"Wrote cumulative log excess return plot to {PLOT_FILE.name}.")
    print_performance_statistics(statistics)
    print_return_correlations(report_returns)


if __name__ == "__main__":
    main()
