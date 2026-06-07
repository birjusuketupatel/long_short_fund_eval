from __future__ import annotations

import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, TypeVar

import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: yfinance. Install it with `python -m pip install yfinance`."
    ) from exc


BASE_DIR = Path(__file__).resolve().parent
FUNDS_FILE = BASE_DIR / "funds.csv"
FUND_RETURNS_FILE = BASE_DIR / "fund_returns.csv"

FUND_RETURN_COLUMNS = ["DATE", "TICKER", "TOTAL_RETURN"]
CHUNK_SIZE = 50
DOWNLOAD_RETRY_ATTEMPTS = 5
DOWNLOAD_RETRY_BACKOFF_SECONDS = (30, 60, 120, 240)

T = TypeVar("T")


def chunked(values: List[str], size: int) -> Iterable[List[str]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def with_retries(label: str, func: Callable[[], T]) -> T:
    last_error: Optional[Exception] = None
    for attempt in range(1, DOWNLOAD_RETRY_ATTEMPTS + 1):
        try:
            return func()
        except Exception as exc:
            last_error = exc
            if attempt == DOWNLOAD_RETRY_ATTEMPTS:
                break

            delay = DOWNLOAD_RETRY_BACKOFF_SECONDS[
                min(attempt - 1, len(DOWNLOAD_RETRY_BACKOFF_SECONDS) - 1)
            ]
            print(
                f"{label} failed on attempt {attempt}/{DOWNLOAD_RETRY_ATTEMPTS}: {exc}"
            )
            print(f"Sleeping {delay} second(s) before retrying.")
            time.sleep(delay)

    raise RuntimeError(
        f"{label} failed after {DOWNLOAD_RETRY_ATTEMPTS} attempt(s)."
    ) from last_error


def load_tickers() -> List[str]:
    if not FUNDS_FILE.exists():
        raise FileNotFoundError(f"Could not find {FUNDS_FILE}")

    funds = pd.read_csv(FUNDS_FILE, dtype={"TICKER": "string"})
    if "TICKER" not in funds.columns:
        raise ValueError(f"{FUNDS_FILE.name} must contain a TICKER column")

    tickers = funds["TICKER"].fillna("").str.strip()
    blank_count = int((tickers == "").sum())
    if blank_count:
        print(f"Skipping {blank_count} row(s) in {FUNDS_FILE.name} with blank TICKER.")

    return sorted(tickers[tickers != ""].drop_duplicates().tolist())


def empty_fund_returns() -> pd.DataFrame:
    return pd.DataFrame(columns=FUND_RETURN_COLUMNS)


def load_existing_fund_returns() -> pd.DataFrame:
    if not FUND_RETURNS_FILE.exists():
        return empty_fund_returns()

    data = pd.read_csv(FUND_RETURNS_FILE)
    missing_columns = set(FUND_RETURN_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"{FUND_RETURNS_FILE.name} is missing required column(s): "
            f"{', '.join(sorted(missing_columns))}"
        )

    data = data[FUND_RETURN_COLUMNS].copy()
    data["DATE"] = pd.to_datetime(data["DATE"], errors="coerce").dt.date
    data["TICKER"] = data["TICKER"].astype("string").str.strip()
    data["TOTAL_RETURN"] = pd.to_numeric(data["TOTAL_RETURN"], errors="coerce")
    data = data.dropna(subset=FUND_RETURN_COLUMNS)
    data = data[data["TICKER"] != ""]
    return data


def latest_date_by_ticker(existing: pd.DataFrame) -> Dict[str, date]:
    if existing.empty:
        return {}
    return existing.groupby("TICKER")["DATE"].max().to_dict()


def yahoo_download(tickers: List[str], start: Optional[date], end: date) -> pd.DataFrame:
    args = {
        "tickers": " ".join(tickers),
        "end": end.isoformat(),
        "auto_adjust": False,
        "actions": False,
        "group_by": "ticker",
        "progress": False,
        "threads": True,
    }
    if start is None:
        args["period"] = "max"
    else:
        args["start"] = start.isoformat()

    return with_retries(
        f"Yahoo Finance download for {len(tickers)} ticker(s)",
        lambda: yf.download(**args),
    )


def extract_adj_close(raw: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(index=raw.index, columns=tickers, dtype="float64")

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        level_1 = raw.columns.get_level_values(1)

        if "Adj Close" in level_0:
            prices = raw["Adj Close"]
        elif "Adj Close" in level_1:
            columns = {}
            for ticker in tickers:
                if ticker in level_0:
                    series = raw[ticker].get("Adj Close")
                    if series is not None:
                        columns[ticker] = series
            prices = pd.DataFrame(columns)
        else:
            prices = pd.DataFrame(index=raw.index, columns=tickers, dtype="float64")
    elif "Adj Close" in raw.columns and len(tickers) == 1:
        prices = raw[["Adj Close"]].rename(columns={"Adj Close": tickers[0]})
    else:
        prices = pd.DataFrame(index=raw.index, columns=tickers, dtype="float64")

    prices.index = pd.to_datetime(prices.index).tz_localize(None).date
    prices = prices.reindex(columns=tickers)
    return prices.apply(pd.to_numeric, errors="coerce")


def prices_to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.empty:
        return empty_fund_returns()

    returns = prices.sort_index().pct_change(fill_method=None)
    returns.index.name = "DATE"
    long = returns.stack(future_stack=True).dropna().rename("TOTAL_RETURN").reset_index()
    long.columns = FUND_RETURN_COLUMNS
    long["DATE"] = pd.to_datetime(long["DATE"]).dt.date
    long["TOTAL_RETURN"] = pd.to_numeric(long["TOTAL_RETURN"], errors="coerce")
    return long.dropna(subset=["TOTAL_RETURN"])


def fetch_missing_fund_returns(
    tickers: List[str],
    last_dates: Dict[str, date],
    today: date,
) -> pd.DataFrame:
    end = today + timedelta(days=1)
    grouped_tickers: Dict[Optional[date], List[str]] = {}

    for ticker in tickers:
        last_date = last_dates.get(ticker)
        if last_date is not None and last_date >= today:
            continue

        start = last_date if last_date is not None else None
        grouped_tickers.setdefault(start, []).append(ticker)

    batches = []
    for start, grouped in grouped_tickers.items():
        for tickers_chunk in chunked(grouped, CHUNK_SIZE):
            start_text = "max history" if start is None else start.isoformat()
            print(
                f"Fetching {len(tickers_chunk)} ticker(s) from Yahoo Finance "
                f"starting {start_text}."
            )
            raw = yahoo_download(tickers_chunk, start, end)
            prices = extract_adj_close(raw, tickers_chunk)

            missing_prices = [
                ticker for ticker in tickers_chunk if prices[ticker].dropna().empty
            ]
            if missing_prices:
                print(f"No adjusted-close data returned for: {', '.join(missing_prices)}")

            returns = prices_to_returns(prices)
            if returns.empty:
                continue

            cutoff = returns["TICKER"].map(last_dates)
            is_new = cutoff.isna() | (returns["DATE"] > cutoff)
            returns = returns[is_new]
            if not returns.empty:
                batches.append(returns)

    if not batches:
        return empty_fund_returns()

    return pd.concat(batches, ignore_index=True)


def write_fund_returns(existing: pd.DataFrame, new_data: pd.DataFrame) -> pd.DataFrame:
    frames = [frame for frame in (existing, new_data) if not frame.empty]
    combined = pd.concat(frames, ignore_index=True) if frames else empty_fund_returns()
    if combined.empty:
        combined = empty_fund_returns()
    else:
        combined = combined.drop_duplicates(subset=["DATE", "TICKER"], keep="last")
        combined = combined.sort_values(["DATE", "TICKER"]).reset_index(drop=True)

    combined.to_csv(FUND_RETURNS_FILE, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {len(combined):,} row(s) to {FUND_RETURNS_FILE.name}.")
    return combined


def update_fund_returns(today: date) -> pd.DataFrame:
    tickers = load_tickers()
    if not tickers:
        raise ValueError(f"No valid tickers found in {FUNDS_FILE.name}")

    existing = load_existing_fund_returns()
    last_dates = latest_date_by_ticker(existing)
    new_data = fetch_missing_fund_returns(tickers, last_dates, today)
    combined = write_fund_returns(existing, new_data)

    if new_data.empty:
        print("No new fund return rows were available.")
    else:
        print(f"Added {len(new_data):,} new fund return row(s).")

    return combined


def main() -> int:
    update_fund_returns(date.today())
    return 0


if __name__ == "__main__":
    sys.exit(main())
