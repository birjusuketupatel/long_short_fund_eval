# Long-Short Fund Factor Loadings

This repository uses factor analysis to evaluate equity long-short mutual
funds. It estimates each fund's exposure to common academic style premia using
daily fund returns and Fama-French developed-market factor data.

The main output is `loadings.csv`, a one-row-per-fund matrix containing
full-sample factor loadings, regression t-statistics, R-squared, sample size, and
a subsample cosine-similarity stability score.

## Files

- `funds.csv`: The fund universe. Each row contains `COMPANY`, `NAME`, and
  `TICKER`.
- `fund_returns.csv`: Daily fund total returns in long format. Required columns
  are `DATE`, `TICKER`, and `TOTAL_RETURN`.
- `download_market_data.py`: Optional helper that downloads or updates
  `fund_returns.csv` from Yahoo Finance adjusted-close prices.
- `loadings.py`: Runs the factor regressions and writes `loadings.csv`.
- `cache/`: Stores downloaded Fama-French factor datasets so later runs do not
  need to download them again.
- `loadings.csv`: Generated output from `loadings.py`.

## Setup

Use Python 3.9 or newer. Install the required packages:

```powershell
python -m pip install numpy pandas pandas-datareader statsmodels yfinance
```

`yfinance` is only needed if you use `download_market_data.py`.

## Updating Fund Returns

To refresh `fund_returns.csv` from Yahoo Finance:

```powershell
python download_market_data.py
```

The downloader reads tickers from `funds.csv`, fetches adjusted-close prices,
converts them to daily total returns, and appends only missing observations.

## Running The Analysis

Run:

```powershell
python loadings.py
```

On the first run, the script downloads these Kenneth French Data Library
datasets through `pandas-datareader`:

- `Developed_5_Factors_Daily`
- `Developed_Mom_Factor_Daily`

Those datasets are cached in `cache/`. Subsequent runs use the cached CSV files
unless they are deleted.

The script prints the resulting matrix to the console and writes:

```text
loadings.csv
```

## Model

For each fund, `loadings.py` regresses daily fund excess returns on six
developed-market factor portfolios:

```text
fund_return - RF = alpha
                 + beta_mkt * Mkt-RF
                 + beta_smb * SMB
                 + beta_hml * HML
                 + beta_rmw * RMW
                 + beta_cma * CMA
                 + beta_wml * WML
                 + error
```

The factors are:

- `Mkt-RF`: Cap-weighted equity market return in excess of government bills.
- `SMB`: Long small-cap stocks and short large-cap stocks.
- `HML`: Long low-valuation stocks and short high-valuation stocks.
- `RMW`: Long highly profitable stocks and short less profitable stocks.
- `CMA`: Long low-reinvestment stocks and short high-reinvestment stocks.
- `WML`: Long recent winners and short recent losers.

## Stability Score

The `subsample_cosine_similarity` column measures whether a fund's factor mix is
stable through time.

For each fund, the script:

1. Runs a full-sample regression.
2. Runs separate yearly regressions for years with at least 125 valid daily
   observations.
3. Computes cosine similarity between each yearly coefficient vector and the
   full-sample coefficient vector.
4. Averages those yearly cosine similarities.

The coefficient vector used for this stability score contains the six factor
loadings: `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`, and `WML`.

A score near `1` means the fund's factor exposures tend to point in the same
direction across subperiods. Lower values indicate a less stable strategy mix.

## Output Columns

`loadings.csv` is ordered so coefficients are grouped on the left and t-stats
are grouped together on the right.

- `COMPANY`: Fund company from `funds.csv`.
- `NAME`: Fund name from `funds.csv`.
- `TICKER`: Fund ticker.
- `alpha`: Daily intercept from the full-sample regression.
- `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`, `WML`: Full-sample factor loadings.
- `r2`: Full-sample regression R-squared.
- `nobs`: Number of daily observations used in the full-sample regression.
- `subsample_cosine_similarity`: Average yearly cosine-similarity stability
  score.
- `alpha_t`: T-statistic for `alpha`.
- `Mkt-RF_t`, `SMB_t`, `HML_t`, `RMW_t`, `CMA_t`, `WML_t`: T-statistics for
  the factor loadings.

## Interpretation

High `r2` means the fund's returns are largely explained by the factor model.
The factor coefficients indicate the style premia the fund appears to harvest.
Positive `alpha` suggests residual return beyond the model, while the t-stat
columns indicate how statistically strong each estimated coefficient is.

The stability score complements the full-sample regression by checking whether
the factor exposures remain similar across years. A fund with attractive
loadings but unstable subsample similarity may be harder to use as a predictable
portfolio building block.
