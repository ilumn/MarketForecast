# MarketForecast
A WIP attempt at stock market prediction using machine learning
Stock Price Prediction Model
This project is a machine learning-based stock price prediction model that uses historical stock price data for prediction. The model uses various technical indicators and XGBoost, a gradient boosting algorithm, to make predictions. This README provides an overview of the project's structure and functionality.

`dashboard`: Will eventually contain a web dashboard for viewing graphs.
`data`: Data directory where historical stock price data is stored.
`database`: Directory for database-related files such as moving the historical data to a database.
`models`: Directory to store numerous trained machine learning models mostly all very minor parameter tweaks from optimization.
`notebooks`: Jupyter notebooks related to the project.
`prototype`: Main directory containing the project's source code (will be moved to training eventually).
`find` params.py: Script for finding optimal hyperparameters (this may very well be a terrible way of accomplishing this but it works so far).
`training`: Directory for training scripts.
`util`: Utility scripts and functions.
`visualizations`: Scripts for various visualization techniques, not pushed right now they are mostly bad or broken.

### Event-driven bars and backtests

From the repository root, install the forecasting dependencies and run a three-bar forecast on the bundled META history.

```bash
python3.10 -m pip install -r requirements-forecast.txt
python3.10 prototype/main.py backtest --ticker META --bar-type range --threshold 5 --horizon 3 --folds 3 --predictions meta-predictions.csv
```

Use `bars` to export the completed candles without fitting a model. For example, these commands download a historical AAPL file with daily volume and group it into bars of at least 400 million shares.

```bash
curl -fL https://raw.githubusercontent.com/matplotlib/mplfinance/493811dac9a203de7ec148fb95504e7d3f400ba5/examples/data/yahoofinance-AAPL-20040819-20180120.csv -o aapl-daily.csv
python3.10 prototype/main.py bars --input aapl-daily.csv --ticker AAPL --bar-type volume --threshold 400000000 --activity --output aapl-volume.csv
```

| `--bar-type` | When the bar closes | Required input |
| --- | --- | --- |
| `time` (default) | At each source candle close, or each completed nonempty minute of trades | Candles or trades |
| `range` | When the running high minus the running low reaches the threshold percent of the first open | OHLC or trades |
| `volume` | When cumulative shares reach the threshold | `volume` or trades |
| `dollar` | When cumulative traded value reaches the threshold | A `dollar_volume` field, both `vwap` and `volume`, or trades |
| `tick` | When the trade count reaches the integer threshold | `trade_count` or trades |

The bundled files in `prototype/data` contain daily OHLC prices and support time and range bars. For external candles, supply `date,open,high,low,close` and any activity columns in the table. For individual trades, supply `timestamp,price,size`. Raw trades contribute one tick and `price × size` in traded value. Column names are case-insensitive. Use `--ticker` to label a file without a ticker column or select one symbol from a mixed file.

Supply candle close timestamps. A date-only row represents that session's close. Intraday timestamps accept ISO 8601 offsets and are normalized to UTC. Equal-time trades retain their input order. Each event bar includes the entire observation that crosses the threshold, records its first and last timestamps and source row count, then starts fresh on the next observation. Bars can span sessions. An unfinished trailing bar is excluded. Daily and minute candles can only resolve a crossing at the end of the source candle. Use individual trades for finer boundaries. In clock mode, a trade in a later minute confirms the preceding trade minute has closed. Empty minutes are skipped.

`--activity` ranks source clock intervals by volume. It reports how much volume and price movement fell in intervals at or below the median versus those above it. Movement is the sum of absolute open-to-close log returns. A zero total is displayed as `n/a`.

#### Evaluating a forecast

The horizon counts completed bars. A three-bar target can be minutes or days away. After a 30-bar feature warm-up, the final 20% of eligible origin timestamps form the holdout. Set `--test-fraction` to change it. With `--folds 3`, the holdout is divided into three consecutive periods. Each fit uses only labels that closed before the first forecast in its period.

XGBoost and a depth-three decision tree predict the log return from the current close. The report compares their price MAE and RMSE with carrying forward the last close. Direction accuracy counts up, down, and flat moves and includes the most common direction in each fold's training data as a baseline. The predictions CSV records the forecast origin, actual target timestamp, fold, actual close, and forecasts. Use the target timestamp to plot predictions against realized prices.

```bash
python3.10 -m unittest discover -s tests -v
```

### Original daily model

To run, execute the main.py script located in the prototype directory. The script loads historical stock price data, preprocesses it, trains the XGBoost model, and evaluates its performance.

```bash
python3.10 prototype/main.py
```
Ensure that you have the necessary Python libraries and dependencies installed. You can modify the script and parameters to customize the model's behavior and hyperparameters.
```bash
python3.10 -m pip install -r requirements.txt
```

### Data
The project uses historical stock price data, which should be placed in the data directory. The data should include columns like 'ticker,' 'date,' 'open,' 'high,' 'low,' 'close,' and other relevant features. The data is separated into 5,541 individual csv files for each ticker.

### Results
The model generates predictions for stock prices and evaluates its performance, displaying metrics such as the Root Mean Squared Error (RMSE) and feature importances, it kind of maybe works depending on how far into the future it tries to predict.

### Visualizations
The project includes visualization scripts for analyzing the model's results, including Bokeh-based plots (visbokeh.py), Matplotlib Finance charts (vismplfinance.py), and Plotly visualizations (visplotly.py). You can explore these visualizations to gain insights into the model's predictions and actual stock prices.

If you happen to know what you are doing unlike me submit a PR :)

### Known issues in the original daily model

- will not predict values above a certain number and the predicions will plateau (mainly a problem when predicting >7days ahead)
- sometimes it looks like there appears noise in the y_test data which should not happen idk, this causes alignment issues in the visualizations
- vastly different performance depending on the stock(s) it is trained on or predicting, likely due to a certain stock's innate trends being more in line with the architecture of the algorithm but thats a theory.
- categorical features like the ticker symbol or other things I might add are dubious in XGBoost, they are currently being converted to numbers and represented that way but there is probably a better method
- when training the model on multiple stocks it falls apart rapidly, maybe this could be fixed with more categorical features like industry, country, or type.
- the pkl format is kind of really bad and should be changed to h5
- I should probably use GitLFS for the dataset 
