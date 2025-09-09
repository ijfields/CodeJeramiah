#!/usr/bin/env python3
"""
TTM Squeeze + EMA Strategy - Converted from TOS ThinkScript

This indicator identifies TTM Squeeze setups with EMA trend confirmation:
- Uses TTM Squeeze (5-dot minimum)
- Triple EMA trend filter (13, 21, 34)
- Entry/exit signals for both bullish and bearish setups

Usage in Lumibot Strategy:
    from libs.indicators.tos_squeeze_ema_strategy import SqueezeEMAStrategy
    
    # In your strategy's on_trading_iteration():
    bars = self.get_historical_prices(asset, 100, "1D")
    signals = SqueezeEMAStrategy.calculate(bars.df)
"""

import pandas as pd
import numpy as np
from typing import Optional, Union

def tos_squeeze_ema_indicator(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    Converted TOS ThinkScript indicator - TTM Squeeze + EMA Strategy
    """
    # Parameters from TOS input declarations
    length = kwargs.get('length', 20)
    nk = kwargs.get('nk', 1.5)  # Keltner Channel multiplier
    nBB = kwargs.get('nBB', 2.0)  # Bollinger Band multiplier
    
    # Calculate TTM Squeeze components
    # Bollinger Bands
    sma = df['close'].rolling(length).mean()
    std = df['close'].rolling(length).std()
    bb_upper = sma + (std * nBB)
    bb_lower = sma - (std * nBB)
    
    # Keltner Channels
    ema = df['close'].ewm(span=length).mean()
    tr = pd.concat([
        df['high'] - df['low'],
        abs(df['high'] - df['close'].shift()),
        abs(df['low'] - df['close'].shift())
    ], axis=1).max(axis=1)
    atr = tr.rolling(length).mean()
    kc_upper = ema + (atr * nk)
    kc_lower = ema - (atr * nk)
    
    # Squeeze condition (BB inside KC)
    squeeze = (bb_upper <= kc_upper) & (bb_lower >= kc_lower)
    df['squeeze'] = squeeze.astype(int)
    
    # EMA calculations
    df['EMA13'] = df['close'].ewm(span=13).mean()
    df['EMA21'] = df['close'].ewm(span=21).mean()
    df['EMA34'] = df['close'].ewm(span=34).mean()
    
    # Trend conditions
    df['bullish'] = (df['EMA13'] > df['EMA21']) & (df['EMA21'] > df['EMA34'])
    df['bearish'] = (df['EMA13'] < df['EMA21']) & (df['EMA21'] < df['EMA34'])
    
    # Five dot squeeze (5 consecutive squeeze bars)
    df['fiveDotSqueeze'] = df['squeeze'].rolling(5).sum() == 0  # 0 means no squeeze in last 5 bars (squeeze release)
    
    # Entry signals
    df['bullishSignal'] = (df['fiveDotSqueeze'] & df['bullish']).astype(int)
    df['bearishSignal'] = (df['fiveDotSqueeze'] & df['bearish']).astype(int)
    
    # Exit signals (EMA crossovers)
    df['exitBullishTrade'] = ((df['EMA13'] < df['EMA21']) & 
                             (df['EMA13'].shift(1) >= df['EMA21'].shift(1))).astype(int)
    df['exitBearishTrade'] = ((df['EMA13'] > df['EMA21']) & 
                             (df['EMA13'].shift(1) <= df['EMA21'].shift(1))).astype(int)
    
    # Add Bollinger Band and Keltner Channel data for reference
    df['bb_upper'] = bb_upper
    df['bb_lower'] = bb_lower
    df['kc_upper'] = kc_upper
    df['kc_lower'] = kc_lower
    
    return df

class SqueezeEMAStrategy:
    """
    Lumibot-compatible wrapper for the TTM Squeeze + EMA Strategy
    """
    
    @staticmethod
    def calculate(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Calculate indicator values
        
        Args:
            df: OHLCV DataFrame
            **kwargs: Indicator parameters
                - length: Period for TTM Squeeze calculation (default: 20)
                - nk: Keltner Channel multiplier (default: 1.5)  
                - nBB: Bollinger Band multiplier (default: 2.0)
            
        Returns:
            DataFrame with indicator columns added
        """
        return tos_squeeze_ema_indicator(df, **kwargs)
    
    @staticmethod
    def get_latest_signals(df: pd.DataFrame, **kwargs) -> dict:
        """
        Get the most recent indicator signals
        
        Args:
            df: OHLCV DataFrame
            **kwargs: Indicator parameters
            
        Returns:
            Dictionary with latest signal values
        """
        result_df = tos_squeeze_ema_indicator(df, **kwargs)
        
        if len(result_df) == 0:
            return {}
        
        latest = result_df.iloc[-1]
        
        return {
            'bullish_signal': bool(latest['bullishSignal']),
            'bearish_signal': bool(latest['bearishSignal']),
            'exit_bullish': bool(latest['exitBullishTrade']),
            'exit_bearish': bool(latest['exitBearishTrade']),
            'squeeze_active': bool(latest['squeeze']),
            'five_dot_squeeze': bool(latest['fiveDotSqueeze']),
            'trend_bullish': bool(latest['bullish']),
            'trend_bearish': bool(latest['bearish']),
            'ema13': latest['EMA13'],
            'ema21': latest['EMA21'],
            'ema34': latest['EMA34'],
            'close_price': latest['close']
        }
    
    @staticmethod
    def is_bullish_entry(df: pd.DataFrame, **kwargs) -> bool:
        """
        Check if current conditions show bullish entry signal
        """
        signals = SqueezeEMAStrategy.get_latest_signals(df, **kwargs)
        return signals.get('bullish_signal', False)
    
    @staticmethod
    def is_bearish_entry(df: pd.DataFrame, **kwargs) -> bool:
        """
        Check if current conditions show bearish entry signal
        """
        signals = SqueezeEMAStrategy.get_latest_signals(df, **kwargs)
        return signals.get('bearish_signal', False)
    
    @staticmethod
    def should_exit_long(df: pd.DataFrame, **kwargs) -> bool:
        """
        Check if long position should be exited
        """
        signals = SqueezeEMAStrategy.get_latest_signals(df, **kwargs)
        return signals.get('exit_bullish', False)
    
    @staticmethod
    def should_exit_short(df: pd.DataFrame, **kwargs) -> bool:
        """
        Check if short position should be exited
        """
        signals = SqueezeEMAStrategy.get_latest_signals(df, **kwargs)
        return signals.get('exit_bearish', False)

# Convenience function for direct use
def squeeze_ema_strategy(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    Direct function call for the indicator
    """
    return SqueezeEMAStrategy.calculate(df, **kwargs)