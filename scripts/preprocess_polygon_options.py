import pandas as pd
import re
from datetime import datetime

RAW_CANDLES = '../data/raw/options_minute_candlesticks_example.csv'
RAW_QUOTES = '../data/raw/options_quotes_example.csv'
OUTPUT = '../data/processed/preprocessed_options_data.csv'

def parse_occ_symbol(symbol):
    m = re.match(r"O:(?P<underlying>[A-Z]+)(?P<exp>\d{6})(?P<type>[CP])(?P<strike>\d{8})", symbol)
    if not m:
        return pd.Series([None]*4)
    underlying = m.group('underlying')
    exp = datetime.strptime(m.group('exp'), "%y%m%d").date()
    opt_type = 'put' if m.group('type') == 'P' else 'call'
    strike = int(m.group('strike')) / 1000
    return pd.Series([underlying, exp, opt_type, strike])

def main():
    # Load candlestick data
    candles = pd.read_csv(RAW_CANDLES)
    candles['datetime'] = pd.to_datetime(candles['window_start'], unit='ns', utc=True)
    candles['datetime_et'] = candles['datetime'].dt.tz_convert('America/New_York')
    candles[['underlying', 'expiration', 'option_type', 'strike']] = candles['ticker'].apply(parse_occ_symbol)
    # Load quotes data
    quotes = pd.read_csv(RAW_QUOTES)
    quotes['datetime'] = pd.to_datetime(quotes['sip_timestamp'], unit='ns', utc=True)
    quotes['datetime_et'] = quotes['datetime'].dt.tz_convert('America/New_York')
    quotes[['underlying', 'expiration', 'option_type', 'strike']] = quotes['ticker'].apply(parse_occ_symbol)
    # Merge on contract and minute
    candles['minute'] = candles['datetime_et'].dt.floor('min')
    quotes['minute'] = quotes['datetime_et'].dt.floor('min')
    merged = pd.merge(
        candles,
        quotes,
        on=['underlying', 'expiration', 'option_type', 'strike', 'minute'],
        how='outer',
        suffixes=('_candle', '_quote')
    )
    final = merged[[
        'underlying', 'expiration', 'option_type', 'strike', 'minute',
        'open', 'high', 'low', 'close', 'volume',
        'bid_price', 'ask_price', 'bid_size', 'ask_size'
    ]]
    final.to_csv(OUTPUT, index=False)
    print(f"Preprocessing complete! Output: {OUTPUT}")

if __name__ == "__main__":
    main() 