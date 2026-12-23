# Data dictionary

The pipeline reads one table with one row per day on which the forward contract has a recorded price. The first column is the date; the others are listed below.

Format and checks. The input is an `.xlsx` file. The first column holds the dates: whole days, unique and increasing. The other columns are exactly the 21 below, in any order, and every cell holds a number. A run needs at least 300 rows; `preco_m0`, `preco_a1` and `preco_a1_etf` must be positive, and `spread_etf` must equal `preco_a1_etf` minus `preco_m0_etf` within 0.05. These checks apply also with `--lenient`. The legacy columns are not modelled but must be present: for a new data set, set `preco_a1_etf` equal to `preco_a1`, `preco_m0_etf` equal to `preco_m0` and `spread_etf` equal to `preco_a1` minus `preco_m0`. The forward contract rolls on the first row of each calendar year.

| Column | Unit | Meaning | Source | Public |
|---|---|---|---|---|
| `preco_a1` | BRL/MWh | Daily price benchmark of the year-ahead (A+1) forward contract, one price per day | trading company, proprietary | no |
| `preco_a1_etf` | index | Continuous series stored in the original table; not used by the specification of the article, which rebuilds the continuous roll-adjusted series from `preco_a1` with a zero return on each annual roll (`Config.continuous_from_raw`) | derived | no |
| `preco_m0` | BRL/MWh | Spot price (PLD), Southeast/Centre-West submarket; until the end of 2020 the copy used in the article is not the official weekly PLD (Sect. 4 of the article) | CCEE | yes |
| `preco_m0_etf` | index | Legacy transformation of the spot price; not modelled, but checked (see above) | derived | n/a |
| `spread_etf` | index | Legacy difference of the two indices; not modelled, but checked (see above) | derived | no |
| `ena_N`, `ena_NE`, `ena_S`, `ena_SE` | MW average | Natural energy inflow by subsystem (North, Northeast, South, Southeast/Centre-West) | ONS | yes |
| `ear_N`, `ear_NE`, `ear_S`, `ear_SE` | MW month | Stored energy by subsystem | ONS | yes |
| `carga_N`, `carga_NE`, `carga_S`, `carga_SE` | MW average | Load by subsystem | ONS | yes |
| `intercambio_NE_SE`, `intercambio_N_NE`, `intercambio_N_SE`, `intercambio_SE_S` | MW average, signed | Interchange between subsystems; positive is export from the first region | ONS | yes |

Timing convention: the row dated t carries the fundamentals of the previous calendar day. The code does not shift them, so the table must already be built this way. The article assumes that the values of day t-1 are available on day t. Lags are counted in rows of the table (trading days), not in calendar days.

No price column is exported. In demo mode all price columns, the spot price included, are synthetic.

## `public_series.csv`

The 16 fundamentals above, one row per calendar day from 1 January 2018 to 4 August 2025, as published by the ONS (first column `date`). The row of the data set dated t holds the values of the day t-1 of this file. The values are the daily figures used to build the data set of the article: natural energy inflow is the gross measure, stored energy the verified one, and interchange the mean of the hourly records of the day. The interchange records of 14 September 2022 are missing for every pair in the source, so those four cells are empty; no value is imputed. Because the pipeline accepts no empty cell, a data set built from this file must fill those cells or drop the row they feed. The data are published by the ONS on its open data portal (https://dados.ons.org.br/) under a Creative Commons Attribution licence, the licence stated there; the MIT licence of the code does not cover them.

## `synthetic_demo_matrix.csv`

A synthetic example of the input table, with the first column `date` and the 21 columns above, so that the format can be seen without the proprietary data. It is the table that `run.py --demo` generates with the seed of the configuration:

- 1358 weekdays drawn at random between 2 January 2018 and 4 August 2025; they are not the days with a recorded forward price;
- the 16 fundamentals of `public_series.csv` on the same dates, not shifted by one day as in the data set of the article;
- five price columns that are random series generated independently of the fundamentals: a random walk with volatility clustering and annual roll jumps for the forward price, an autoregressive series in logs for the spot price, and the legacy columns derived from them.

None of its prices is a real price, and the table gives none of the results of the article.
