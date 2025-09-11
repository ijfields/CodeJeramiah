"""
Credit Spread P&L Calculation Tests

This module tests the profit and loss calculations for credit spreads
to ensure they match the actual performance described in the video transcript.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import math


class CreditSpreadCalculator:
    """Calculator for credit spread P&L and Greeks"""
    
    def __init__(self):
        """Initialize credit spread calculator"""
        self.risk_free_rate = 0.05  # 5% risk-free rate
        
    def black_scholes_price(self, 
                           S: float, 
                           K: float, 
                           T: float, 
                           r: float, 
                           sigma: float, 
                           option_type: str = 'call') -> float:
        """
        Calculate Black-Scholes option price
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (in years)
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'
        
        Returns:
            Option price
        """
        if T <= 0:
            # At expiration
            if option_type.lower() == 'call':
                return max(S - K, 0)
            else:
                return max(K - S, 0)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        from scipy.stats import norm
        
        if option_type.lower() == 'call':
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            
        return price
    
    def calculate_credit_spread_pnl(self, 
                                   underlying_price: float,
                                   short_strike: float,
                                   long_strike: float,
                                   spread_type: str,
                                   entry_premium: float,
                                   current_premium: Optional[float] = None,
                                   time_to_expiry: float = 0.25,  # 3 months default
                                   volatility: float = 0.20) -> Dict[str, float]:
        """
        Calculate credit spread P&L
        
        Args:
            underlying_price: Current underlying price
            short_strike: Short option strike price
            long_strike: Long option strike price
            spread_type: 'call' or 'put'
            entry_premium: Premium received when opening spread
            current_premium: Current spread premium (if None, calculated)
            time_to_expiry: Time to expiration in years
            volatility: Implied volatility
        
        Returns:
            Dictionary with P&L calculations
        """
        
        # Calculate current spread value if not provided
        if current_premium is None:
            short_option_price = self.black_scholes_price(
                underlying_price, short_strike, time_to_expiry, 
                self.risk_free_rate, volatility, spread_type
            )
            long_option_price = self.black_scholes_price(
                underlying_price, long_strike, time_to_expiry,
                self.risk_free_rate, volatility, spread_type
            )
            current_premium = short_option_price - long_option_price
        
        # P&L calculation (for credit spreads, profit when premium decreases)
        pnl_per_spread = entry_premium - current_premium
        pnl_per_contract = pnl_per_spread * 100  # Convert to per-contract basis
        
        # Calculate maximum profit and loss
        spread_width = abs(short_strike - long_strike)
        max_profit = entry_premium * 100
        max_loss = (spread_width - entry_premium) * 100
        
        # Calculate profit percentage
        profit_percentage = pnl_per_contract / max_profit if max_profit > 0 else 0
        
        return {
            'pnl_per_contract': pnl_per_contract,
            'pnl_per_spread': pnl_per_spread,
            'current_premium': current_premium,
            'entry_premium': entry_premium,
            'max_profit': max_profit,
            'max_loss': max_loss,
            'profit_percentage': profit_percentage,
            'spread_width': spread_width
        }
    
    def validate_transcript_trades(self) -> Dict[str, Dict]:
        """Validate P&L calculations match transcript figures"""
        
        # Trade 1: 15-min ORB Call Credit Spread
        # Entry: 85¢, Exit: 50¢ = $35 profit per contract
        trade_1 = self.calculate_credit_spread_pnl(
            underlying_price=5540.0,  # Approximate SPX level
            short_strike=5535.0,      # Call credit spread
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            current_premium=0.50,
            time_to_expiry=0.0027,    # Same day expiration (~4 hours)
            volatility=0.15
        )
        
        # Trade 2: Magic 8-ball (same strikes, different exit)
        # Entry: 85¢, Exit: 40¢ = $45 profit per contract
        trade_2 = self.calculate_credit_spread_pnl(
            underlying_price=5540.0,
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            current_premium=0.40,
            time_to_expiry=0.0014,    # Later in day
            volatility=0.12
        )
        
        # Trade 3: 60-min ORB (10-wide spread)
        # Exit: 55¢ (estimate entry premium for 10-wide spread)
        trade_3 = self.calculate_credit_spread_pnl(
            underlying_price=5540.0,
            short_strike=5530.0,      # 10-wide call spread
            long_strike=5540.0,
            spread_type='call',
            entry_premium=1.20,       # Estimated for 10-wide
            current_premium=0.55,
            time_to_expiry=0.0014,
            volatility=0.12
        )
        
        return {
            'trade_1_15min_orb': trade_1,
            'trade_2_magic8ball': trade_2,
            'trade_3_60min_orb': trade_3
        }


class TestCreditSpreadPnL:
    """Test suite for credit spread P&L calculations"""
    
    @pytest.fixture
    def calculator(self):
        """Create calculator instance"""
        return CreditSpreadCalculator()
    
    def test_basic_credit_spread_pnl(self, calculator):
        """Test basic credit spread P&L calculation"""
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5540.0,
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            current_premium=0.50
        )
        
        # Should match transcript: 85¢ - 50¢ = 35¢ = $35 per contract
        expected_pnl = (0.85 - 0.50) * 100
        assert abs(result['pnl_per_contract'] - expected_pnl) < 0.01, f"Expected ${expected_pnl}, got ${result['pnl_per_contract']}"
    
    def test_transcript_trade_1_validation(self, calculator):
        """Test July 7th Trade 1: 15-min ORB validation"""
        trades = calculator.validate_transcript_trades()
        trade_1 = trades['trade_1_15min_orb']
        
        # Validate against transcript figures
        expected_profit = 35.0  # $35 per contract
        actual_profit = trade_1['pnl_per_contract']
        
        assert abs(actual_profit - expected_profit) < 1.0, f"Trade 1 should yield ${expected_profit}, got ${actual_profit}"
        assert trade_1['spread_width'] == 5.0, "Should be 5-wide spread"
        assert trade_1['entry_premium'] == 0.85, "Entry should be 85¢"
    
    def test_transcript_trade_2_validation(self, calculator):
        """Test July 7th Trade 2: Magic 8-ball validation"""
        trades = calculator.validate_transcript_trades()
        trade_2 = trades['trade_2_magic8ball']
        
        # Validate against transcript figures
        expected_profit = 45.0  # $45 per contract
        actual_profit = trade_2['pnl_per_contract']
        
        assert abs(actual_profit - expected_profit) < 1.0, f"Trade 2 should yield ${expected_profit}, got ${actual_profit}"
        assert trade_2['spread_width'] == 5.0, "Should be same 5-wide spread"
        assert trade_2['entry_premium'] == 0.85, "Entry should be same 85¢"
    
    def test_transcript_trade_3_validation(self, calculator):
        """Test July 7th Trade 3: 60-min ORB validation"""
        trades = calculator.validate_transcript_trades()
        trade_3 = trades['trade_3_60min_orb']
        
        # Validate 10-wide spread characteristics
        assert trade_3['spread_width'] == 10.0, "Should be 10-wide spread"
        assert trade_3['current_premium'] == 0.55, "Exit should be 55¢"
        
        # Profit should be reasonable for 10-wide spread
        assert trade_3['pnl_per_contract'] > 50.0, "10-wide spread should generate more profit"
        assert trade_3['pnl_per_contract'] < 100.0, "Profit should be realistic"
    
    def test_max_profit_calculation(self, calculator):
        """Test maximum profit calculation for credit spreads"""
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5540.0,
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            current_premium=0.0  # Spread expires worthless (max profit)
        )
        
        expected_max_profit = 0.85 * 100  # 85¢ = $85 per contract
        assert abs(result['pnl_per_contract'] - expected_max_profit) < 0.01, "Should achieve maximum profit"
        assert result['profit_percentage'] == 1.0, "Should be 100% profit"
    
    def test_max_loss_calculation(self, calculator):
        """Test maximum loss calculation for credit spreads"""
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5530.0,  # At short strike (max loss for call spread)
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            current_premium=5.0  # Spread fully against us
        )
        
        # Max loss = spread width - premium received = 5.0 - 0.85 = 4.15 = $415
        expected_max_loss = (5.0 - 0.85) * 100
        assert abs(result['max_loss'] - expected_max_loss) < 0.01, f"Max loss should be ${expected_max_loss}"
    
    def test_put_credit_spread_pnl(self, calculator):
        """Test put credit spread P&L calculation"""
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5545.0,  # Above strikes (favorable for put spread)
            short_strike=5540.0,      # Put credit spread: sell higher, buy lower
            long_strike=5535.0,
            spread_type='put',
            entry_premium=0.90,
            current_premium=0.30
        )
        
        expected_profit = (0.90 - 0.30) * 100
        assert abs(result['pnl_per_contract'] - expected_profit) < 0.01, "Put spread P&L should be correct"
        assert result['spread_width'] == 5.0, "Put spread width should be 5"
    
    def test_time_decay_impact(self, calculator):
        """Test time decay impact on credit spread profitability"""
        # Same spread, different times to expiry
        base_params = {
            'underlying_price': 5540.0,
            'short_strike': 5535.0,
            'long_strike': 5540.0,
            'spread_type': 'call',
            'entry_premium': 0.85,
            'volatility': 0.15
        }
        
        # Early in day (more time value)
        early_result = calculator.calculate_credit_spread_pnl(
            **base_params, 
            time_to_expiry=0.0083  # 2 hours
        )
        
        # Later in day (less time value)
        late_result = calculator.calculate_credit_spread_pnl(
            **base_params,
            time_to_expiry=0.0014  # 20 minutes
        )
        
        # Credit spreads benefit from time decay
        assert late_result['current_premium'] < early_result['current_premium'], "Time decay should reduce spread value"
        assert late_result['pnl_per_contract'] > early_result['pnl_per_contract'], "Later time should be more profitable"
    
    def test_volatility_impact(self, calculator):
        """Test volatility impact on credit spread values"""
        base_params = {
            'underlying_price': 5540.0,
            'short_strike': 5535.0,
            'long_strike': 5540.0,
            'spread_type': 'call',
            'entry_premium': 0.85,
            'time_to_expiry': 0.0027
        }
        
        # High volatility
        high_vol_result = calculator.calculate_credit_spread_pnl(
            **base_params,
            volatility=0.25
        )
        
        # Low volatility  
        low_vol_result = calculator.calculate_credit_spread_pnl(
            **base_params,
            volatility=0.10
        )
        
        # Credit spreads benefit from falling volatility
        assert low_vol_result['current_premium'] < high_vol_result['current_premium'], "Lower vol should reduce spread value"
        assert low_vol_result['pnl_per_contract'] > high_vol_result['pnl_per_contract'], "Lower vol should be more profitable"
    
    def test_profit_target_achievement(self, calculator):
        """Test profit target achievement with different price movements"""
        # Test 35¢ profit target (from transcript)
        target_profit_premium = 0.85 - 0.35  # Entry 85¢, target 35¢ profit = 50¢ exit
        
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5540.0,
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            current_premium=target_profit_premium
        )
        
        expected_profit = 0.35 * 100  # $35
        assert abs(result['pnl_per_contract'] - expected_profit) < 0.01, "Should achieve target profit"
        
        # Check profit percentage
        profit_pct = result['profit_percentage']
        assert 0.35 <= profit_pct <= 0.45, f"Profit percentage should be reasonable: {profit_pct}"
    
    def test_follow_through_requirement(self, calculator):
        """Test 10-point follow-through requirement from transcript"""
        # From transcript: "You only need 10 points of follow through to achieve profit target"
        
        base_price = 5540.0
        follow_through = 10.0  # points
        
        # Test call credit spread with 10-point downside follow-through
        favorable_price = base_price - follow_through  # 5530.0
        
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=favorable_price,
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            time_to_expiry=0.0027,
            volatility=0.15
        )
        
        # With 10-point favorable movement, should achieve significant profit
        assert result['pnl_per_contract'] >= 30.0, "10-point follow-through should achieve good profit"
        assert result['profit_percentage'] >= 0.35, "Should achieve at least 35% of max profit"
    
    def test_risk_reward_ratios(self, calculator):
        """Test risk/reward ratios are reasonable"""
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5540.0,
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85
        )
        
        risk_reward_ratio = result['max_loss'] / result['max_profit']
        
        # For credit spreads, risk is typically higher than reward
        assert 3.0 <= risk_reward_ratio <= 8.0, f"Risk/reward ratio should be reasonable: {risk_reward_ratio}"
        
        # But with high win rate (92% from transcript), expected value should be positive
        expected_value = (0.92 * result['max_profit']) - (0.08 * result['max_loss'])
        assert expected_value > 0, "With 92% win rate, expected value should be positive"
    
    def test_spread_width_impact(self, calculator):
        """Test impact of different spread widths"""
        base_params = {
            'underlying_price': 5540.0,
            'spread_type': 'call',
            'entry_premium': 0.85,
            'current_premium': 0.50,
            'time_to_expiry': 0.0027,
            'volatility': 0.15
        }
        
        # 5-wide spread
        narrow_result = calculator.calculate_credit_spread_pnl(
            short_strike=5535.0,
            long_strike=5540.0,
            **base_params
        )
        
        # 10-wide spread (adjust entry premium)
        wide_params = base_params.copy()
        wide_params['entry_premium'] = 1.20  # Wider spreads have higher premiums
        wide_result = calculator.calculate_credit_spread_pnl(
            short_strike=5530.0,
            long_strike=5540.0,
            **wide_params
        )
        
        # Wider spreads should have higher maximum profit and loss
        assert wide_result['max_profit'] > narrow_result['max_profit'], "Wider spread should have higher max profit"
        assert wide_result['max_loss'] > narrow_result['max_loss'], "Wider spread should have higher max loss"
        assert wide_result['spread_width'] == 10.0, "Wide spread should be 10 points"
        assert narrow_result['spread_width'] == 5.0, "Narrow spread should be 5 points"
    
    def test_same_day_expiration_behavior(self, calculator):
        """Test behavior near same-day expiration (0 DTE)"""
        # Very close to expiration
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5540.0,
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            time_to_expiry=0.0003,  # ~15 minutes
            volatility=0.15
        )
        
        # Near expiration, time value should be minimal
        # For call spread with underlying at 5540 and strikes 5535/5540,
        # intrinsic value should dominate
        assert result['current_premium'] < 0.50, "Near expiration, premium should be mostly intrinsic"
        
        # P&L should be favorable due to time decay
        assert result['pnl_per_contract'] > 20.0, "Time decay should create profit"


class TestRealWorldScenarios:
    """Test real-world trading scenarios"""
    
    @pytest.fixture
    def calculator(self):
        return CreditSpreadCalculator()
    
    def test_gap_down_scenario(self, calculator):
        """Test performance during gap down (favorable for call spreads)"""
        # Simulate overnight gap down of 100 points (from transcript)
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5440.0,  # 100-point gap down
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            time_to_expiry=0.0027,
            volatility=0.25  # Higher vol due to gap
        )
        
        # Large favorable move should result in significant profit
        assert result['pnl_per_contract'] > 70.0, "Gap down should create large profit for call spread"
        assert result['profit_percentage'] > 0.80, "Should capture most of maximum profit"
    
    def test_gap_up_scenario(self, calculator):
        """Test performance during gap up (unfavorable for call spreads)"""
        # Simulate gap up scenario
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5640.0,  # 100-point gap up
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            time_to_expiry=0.0027,
            volatility=0.25
        )
        
        # Large unfavorable move should result in maximum loss
        assert result['pnl_per_contract'] < -300.0, "Gap up should create large loss for call spread"
        
        # This validates why transcript trader uses position sizing and filtering
    
    def test_sideways_market_scenario(self, calculator):
        """Test performance in sideways market (ideal for credit spreads)"""
        # Price stays near strikes but doesn't breach
        result = calculator.calculate_credit_spread_pnl(
            underlying_price=5538.0,  # Between strikes
            short_strike=5535.0,
            long_strike=5540.0,
            spread_type='call',
            entry_premium=0.85,
            time_to_expiry=0.0007,  # Near expiration
            volatility=0.12
        )
        
        # Sideways action with time decay should be profitable
        assert result['pnl_per_contract'] > 40.0, "Sideways market should be profitable"
        assert result['profit_percentage'] > 0.50, "Should capture good portion of max profit"
    
    def test_high_volatility_impact(self, calculator):
        """Test impact of high volatility on spreads"""
        base_params = {
            'underlying_price': 5540.0,
            'short_strike': 5535.0,
            'long_strike': 5540.0,
            'spread_type': 'call',
            'entry_premium': 0.85,
            'time_to_expiry': 0.0027
        }
        
        # Normal volatility
        normal_vol_result = calculator.calculate_credit_spread_pnl(
            volatility=0.15, **base_params
        )
        
        # High volatility (volatile day from transcript)
        high_vol_result = calculator.calculate_credit_spread_pnl(
            volatility=0.40, **base_params
        )
        
        # High volatility should increase option values
        assert high_vol_result['current_premium'] > normal_vol_result['current_premium'], "High vol should increase spread value"
        assert high_vol_result['pnl_per_contract'] < normal_vol_result['pnl_per_contract'], "High vol should reduce profits"


if __name__ == "__main__":
    # Run individual validation
    calc = CreditSpreadCalculator()
    trades = calc.validate_transcript_trades()
    
    print("Transcript Trade Validation Results:")
    print("=" * 50)
    
    for trade_name, trade_data in trades.items():
        print(f"\n{trade_name}:")
        print(f"  P&L per contract: ${trade_data['pnl_per_contract']:.2f}")
        print(f"  Entry premium: ${trade_data['entry_premium']:.2f}")
        print(f"  Current premium: ${trade_data['current_premium']:.2f}")
        print(f"  Spread width: {trade_data['spread_width']} points")
        print(f"  Profit %: {trade_data['profit_percentage']:.1%}")
    
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])