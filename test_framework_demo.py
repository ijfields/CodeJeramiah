#!/usr/bin/env python3
"""
Demo script to test the ORB validation framework
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

def main():
    print("ORB Strategy Validation Test Framework")
    print("=" * 50)
    
    try:
        # Test credit spread calculator
        from tests.orb_validation.test_credit_spread_pnl import CreditSpreadCalculator
        
        calc = CreditSpreadCalculator()
        trades = calc.validate_transcript_trades()
        
        print("✓ Credit spread calculator working")
        print(f"   Trade 1 P&L: ${trades['trade_1_15min_orb']['pnl_per_contract']:.2f}")
        print(f"   Trade 2 P&L: ${trades['trade_2_magic8ball']['pnl_per_contract']:.2f}")
        print(f"   Trade 3 P&L: ${trades['trade_3_60min_orb']['pnl_per_contract']:.2f}")
        
        # Verify they match transcript expectations
        expected = [35.0, 45.0, 65.0]
        actual = [
            trades['trade_1_15min_orb']['pnl_per_contract'],
            trades['trade_2_magic8ball']['pnl_per_contract'],
            trades['trade_3_60min_orb']['pnl_per_contract']
        ]
        
        matches = [abs(a - e) < 1.0 for a, e in zip(actual, expected)]
        print(f"   Transcript matches: {sum(matches)}/3")
        
        # Test ORB detector
        from tests.orb_validation.test_orb_detector import ORBDetector
        detector = ORBDetector()
        print("✓ ORB detector working")
        
        # Test performance validator
        from tests.orb_validation.test_performance_metrics import PerformanceMetricsValidator
        validator = PerformanceMetricsValidator()
        benchmarks = validator.transcript_benchmarks
        print("✓ Performance validator working")
        print(f"   Target win rate: {benchmarks['win_rate']:.1%}")
        print(f"   15-min profit target: ${benchmarks['profit_target_15min']}")
        
        print()
        print("✓ Test framework is ready!")
        print("📁 Location: tests/orb_validation/")
        print("🚀 Run full suite with: python -m tests.orb_validation.test_runner")
        print("🧪 Run specific tests with: pytest tests/orb_validation/ -v")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()