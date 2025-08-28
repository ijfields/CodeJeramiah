Dr b has many videos focoung on using the ttm squeeze indicator. She uses additional filters to identitfy entries and exits. Her videos are 2-4 years old. At the end of this process iwould like to have

1 - lumibot strategy (ies) that implement her strategies
2 - confirmed trades that we backtest. (for instance, the tool profiable trades with TEAM and SQ on 7/21/22 re: https://www.youtube.com/watch?v=sbX2Li3SS6E
3 - the functuons may be a in a separate file so they can eaisily but used in future strategies

4 - i have an automated rbi (reasearch, backtest, implement) system that i tried to modify. the original system get a video/pdf/text and extracts the strategy to implement it with lumibot for backttesting, demo and live trading. I'd like to use all of dr. b's videos
- create the stategies and indicators (she uses TTM Squuese, stacked emas and ttm histogram there may be more) the current modifed scripts do not extract the transcripts from the videos. 

5 - Dr B uses ttm squeese, ttm wave,  stacked emaa [8, 21, 34, 55, 89] to identify swing trades based on weekly,  daily or 4h. https://www.youtube.com/watch?v=wPFEmQv7ipk  etsy 4/12/23 put ext  5/13/23


6 - the play lists: https://www.youtube.com/watch?v=Y97GBPT94yI&list=PLZ4Dt2t2aBMdcT91tGlMw_VKZMahsrg5l , https://www.youtube.com/watch?v=SLzRbD19yKY&list=

7 - confirmed trades: meta, nike, roku 2hr https://www.youtube.com/watch?v=Pmkm4-p0b64

8 - 1h https://www.youtube.com/watch?v=l6TgyJDziw4 tesla, jd,  low, bynd  2/22/21

-----------------

"Stacked EMA" in Python, particularly in financial analysis, refers to the concept of using multiple Exponential Moving Averages (EMAs) of different periods to identify and confirm trend strength and direction. The "stacking" refers to the visual arrangement where shorter-period EMAs are above longer-period EMAs in an uptrend, and vice-versa in a downtrend.
Here's how to implement and interpret stacked EMAs in Python:
1. Calculating EMAs:
You can calculate EMAs using libraries like Pandas. The ewm() method in Pandas DataFrames is specifically designed for exponentially weighted functions, including EMA.
Python

import pandas as pd

# Sample data (replace with your actual price data)
data = {'Close': [10, 12, 11, 13, 15, 14, 16, 18, 17, 19, 21, 20, 22, 24, 23]}
df = pd.DataFrame(data)

# Calculate EMAs with different periods
df['EMA_8'] = df['Close'].ewm(span=8, adjust=False).mean()
df['EMA_21'] = df['Close'].ewm(span=21, adjust=False).mean()
df['EMA_34'] = df['Close'].ewm(span=34, adjust=False).mean()
2. Defining Stacked Conditions:
The "stacked" condition implies a specific order of the EMAs. For example, a "bull stacked" condition might be: EMA (short period) > EMA (medium period) and EMA (medium period) > EMA (long period).
Python

# Define bullish and bearish stacked conditions
df['bullStacked'] = (df['EMA_8'] > df['EMA_21']) & \
                    (df['EMA_21'] > df['EMA_34'])

df['bearStacked'] = (df['EMA_8'] < df['EMA_21']) & \
                    (df['EMA_21'] < df['EMA_34'])
3. Visualizing and Interpreting:
You can plot these EMAs to visually inspect the stacking. When the EMAs are clearly stacked and sloping in one direction (e.g., all rising and ordered from shortest to longest for an uptrend), it suggests a strong trend.
Python

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.plot(df['Close'], label='Close Price')
plt.plot(df['EMA_8'], label='EMA 8')
plt.plot(df['EMA_21'], label='EMA 21')
plt.plot(df['EMA_34'], label='EMA 34')
plt.title('Stacked EMAs')
plt.legend()
plt.grid(True)
plt.show()
Interpretation:
Bullish Stack:
Shorter-period EMAs are above longer-period EMAs, and all are sloping upwards. This indicates a strong uptrend.
Bearish Stack:
Shorter-period EMAs are below longer-period EMAs, and all are sloping downwards. This indicates a strong downtrend.
Non-Stacked/Choppy:
EMAs are intertwined or flat, indicating a neutral or consolidating market.
By using stacked EMAs, traders and analysts can gain a visual and quantifiable understanding of trend strength and potential entry/exit points.

---------------------
TTM Histogram
A histogram associated with the TTM Squeeze indicator in Python is typically used to visualize the momentum component of the indicator. The TTM Squeeze is a technical analysis tool that identifies periods of low volatility (the "squeeze") and potential breakout points. Its histogram component represents momentum, often colored to indicate increasing or decreasing momentum, and whether it is above or below the zero line.
To create a TTM Squeeze histogram in Python, one would generally:
Calculate the TTM Squeeze components: This involves calculating Bollinger Bands, Keltner Channels, and a momentum oscillator (often based on a modified MACD or similar).
Generate the histogram data: The momentum oscillator values are used to create the histogram bars.
Plot the histogram: Libraries like matplotlib or seaborn are used to visualize the histogram. The bars are often colored based on momentum direction and position relative to the zero line (e.g., increasing momentum above zero, decreasing momentum below zero).
Example (conceptual):
Python

import matplotlib.pyplot as plt
import numpy as np

# Assuming 'momentum_data' is a list or array of calculated momentum values
# from your TTM Squeeze indicator.
momentum_data = np.random.randn(100) # Replace with actual TTM momentum data

# Create the histogram
plt.hist(momentum_data, bins=20, edgecolor='black')

# Add labels and title
plt.xlabel("Momentum Value")
plt.ylabel("Frequency")
plt.title("TTM Squeeze Momentum Histogram")

# Display the plot
plt.show()
This conceptual example demonstrates the basic plotting of a histogram using matplotlib. In a real-world TTM Squeeze implementation, the momentum_data would be derived from the specific calculations of the TTM Squeeze indicator, and the plotting would likely involve conditional coloring of bars based on momentum trends.