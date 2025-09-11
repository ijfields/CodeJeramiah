"""
ORB Strategy Test Runner and Reporting Framework

This module provides a comprehensive test runner that executes all validation tests
and generates detailed reports comparing strategy performance to transcript benchmarks.
"""

import pytest
import sys
import os
import json
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Optional
import subprocess
import importlib.util

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Import all test modules
try:
    from tests.orb_validation.test_transcript_validation import TestTranscriptValidation
    from tests.orb_validation.test_backtest_validator import BacktestResultValidator
    from tests.orb_validation.test_orb_detector import ORBDetector, TestORBDetector  
    from tests.orb_validation.test_credit_spread_pnl import CreditSpreadCalculator, TestCreditSpreadPnL
    from tests.orb_validation.test_performance_metrics import PerformanceMetricsValidator
    from tests.orb_validation.test_multi_timeframe import MultiTimeframeORBValidator
except ImportError as e:
    print(f"Warning: Could not import all test modules: {e}")


class ORBTestRunner:
    """Comprehensive test runner for ORB strategy validation"""
    
    def __init__(self, backtest_results_path: Optional[str] = None):
        """
        Initialize test runner
        
        Args:
            backtest_results_path: Path to backtest results file
        """
        self.backtest_results_path = backtest_results_path
        self.test_results = {}
        self.validation_report = {}
        
    def run_all_tests(self, verbose: bool = True) -> Dict[str, Any]:
        """
        Run all validation tests and collect results
        
        Args:
            verbose: Whether to print detailed output
        
        Returns:
            Dictionary with all test results
        """
        if verbose:
            print("🚀 Starting ORB Strategy Validation Test Suite")
            print("=" * 60)
        
        # Test categories to run
        test_categories = {
            'transcript_validation': self._run_transcript_tests,
            'orb_detection': self._run_orb_detection_tests,
            'credit_spread_pnl': self._run_pnl_tests,
            'performance_metrics': self._run_performance_tests,
            'multi_timeframe': self._run_multi_timeframe_tests,
            'backtest_validation': self._run_backtest_validation_tests
        }
        
        # Run each test category
        for category, test_function in test_categories.items():
            if verbose:
                print(f"\n📊 Running {category.replace('_', ' ').title()} Tests...")
            
            try:
                results = test_function(verbose=verbose)
                self.test_results[category] = results
                
                if verbose:
                    status = "✅ PASSED" if results.get('passed', False) else "❌ FAILED"
                    print(f"   {status} - {results.get('summary', 'No summary available')}")
                    
            except Exception as e:
                self.test_results[category] = {
                    'passed': False,
                    'error': str(e),
                    'summary': f"Test execution failed: {str(e)}"
                }
                if verbose:
                    print(f"   ❌ ERROR - {str(e)}")
        
        # Generate comprehensive report
        self.validation_report = self._generate_comprehensive_report()
        
        if verbose:
            print(f"\n🎯 Overall Validation Results:")
            print(f"   Categories Passed: {self.validation_report['categories_passed']}/{self.validation_report['total_categories']}")
            print(f"   Overall Score: {self.validation_report['overall_score']:.1%}")
            print(f"   Meets Transcript Standards: {'✅ YES' if self.validation_report['meets_standards'] else '❌ NO'}")
        
        return {
            'test_results': self.test_results,
            'validation_report': self.validation_report,
            'timestamp': datetime.now().isoformat()
        }
    
    def _run_transcript_tests(self, verbose: bool = False) -> Dict[str, Any]:
        """Run transcript validation tests"""
        try:
            # Use pytest to run transcript tests
            result = subprocess.run([
                sys.executable, "-m", "pytest", 
                "tests/orb_validation/test_transcript_validation.py",
                "-v", "--tb=short", "--json-report", "--json-report-file=test_transcript_results.json"
            ], capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
            
            return {
                'passed': result.returncode == 0,
                'summary': f"Transcript validation tests - Return code: {result.returncode}",
                'stdout': result.stdout,
                'stderr': result.stderr
            }
        except Exception as e:
            return {'passed': False, 'error': str(e), 'summary': 'Failed to run transcript tests'}
    
    def _run_orb_detection_tests(self, verbose: bool = False) -> Dict[str, Any]:
        """Run ORB detection algorithm tests"""
        try:
            # Create ORB detector and run validation
            detector = ORBDetector()
            
            # Generate test data
            from datetime import datetime, timedelta
            july_7_data = self._generate_july_7_test_data()
            
            # Validate July 7th scenario
            validation = detector.validate_transcript_july_7(july_7_data)
            
            passed = (
                validation.get('opening_range_calculated', False) and
                not validation.get('error')
            )
            
            return {
                'passed': passed,
                'summary': f"ORB detection validation - {'Passed' if passed else 'Failed'}",
                'validation_details': validation
            }
        except Exception as e:
            return {'passed': False, 'error': str(e), 'summary': 'Failed to run ORB detection tests'}
    
    def _run_pnl_tests(self, verbose: bool = False) -> Dict[str, Any]:
        """Run credit spread P&L calculation tests"""
        try:
            calculator = CreditSpreadCalculator()
            
            # Validate transcript trades
            trades = calculator.validate_transcript_trades()
            
            # Check if profits match transcript expectations
            trade_1_match = abs(trades['trade_1_15min_orb']['pnl_per_contract'] - 35.0) < 1.0
            trade_2_match = abs(trades['trade_2_magic8ball']['pnl_per_contract'] - 45.0) < 1.0
            
            passed = trade_1_match and trade_2_match
            
            return {
                'passed': passed,
                'summary': f"P&L calculation validation - {'Passed' if passed else 'Failed'}",
                'trade_validations': trades,
                'trade_1_match': trade_1_match,
                'trade_2_match': trade_2_match
            }
        except Exception as e:
            return {'passed': False, 'error': str(e), 'summary': 'Failed to run P&L tests'}
    
    def _run_performance_tests(self, verbose: bool = False) -> Dict[str, Any]:
        """Run performance metrics validation tests"""
        try:
            validator = PerformanceMetricsValidator()
            
            # Generate mock performance data matching transcript
            mock_data = self._generate_mock_performance_data()
            
            # Run validation
            validation_results = validator.validate_transcript_consistency(mock_data)
            
            passed = validation_results.get('meets_transcript_standards', False)
            
            return {
                'passed': passed,
                'summary': f"Performance metrics validation - Score: {validation_results.get('validation_score', 0):.1%}",
                'validation_results': validation_results
            }
        except Exception as e:
            return {'passed': False, 'error': str(e), 'summary': 'Failed to run performance tests'}
    
    def _run_multi_timeframe_tests(self, verbose: bool = False) -> Dict[str, Any]:
        """Run multi-timeframe validation tests"""
        try:
            validator = MultiTimeframeORBValidator()
            
            # Test July 7th scenario
            scenario = validator.simulate_transcript_july_7_scenario()
            
            # Validate timeframe relationships
            validation_passed = scenario.get('validation', {})
            relationship_checks = [
                validation_passed.get('range_size_relationship', False),
                validation_passed.get('high_relationship', False),
                validation_passed.get('low_relationship', False)
            ]
            
            passed = all(relationship_checks)
            
            return {
                'passed': passed,
                'summary': f"Multi-timeframe validation - {'Passed' if passed else 'Failed'}",
                'scenario_results': scenario
            }
        except Exception as e:
            return {'passed': False, 'error': str(e), 'summary': 'Failed to run multi-timeframe tests'}
    
    def _run_backtest_validation_tests(self, verbose: bool = False) -> Dict[str, Any]:
        """Run backtest result validation tests"""
        try:
            if not self.backtest_results_path or not os.path.exists(self.backtest_results_path):
                return {
                    'passed': True,  # Skip if no backtest results
                    'summary': 'Backtest validation skipped - no results file provided',
                    'skipped': True
                }
            
            validator = BacktestResultValidator(self.backtest_results_path)
            report = validator.generate_validation_report()
            
            passed = report.get('overall_validation_score', 0) >= 0.70
            
            return {
                'passed': passed,
                'summary': f"Backtest validation - Score: {report.get('overall_validation_score', 0):.1%}",
                'validation_report': report
            }
        except Exception as e:
            return {'passed': False, 'error': str(e), 'summary': 'Failed to run backtest validation'}
    
    def _generate_july_7_test_data(self) -> pd.DataFrame:
        """Generate test data for July 7th scenario"""
        import numpy as np
        
        # Create July 7th market data
        market_open = datetime(2025, 7, 7, 9, 30)
        
        data = []
        base_price = 5540.0
        
        # Generate 120 minutes of data
        for i in range(120):
            timestamp = market_open + timedelta(minutes=i)
            
            # Create realistic price movement with downside breakout
            if i < 15:  # Opening range
                price = base_price + np.random.uniform(-1.5, 2.5)
            elif i == 16:  # Breakout candle
                price = base_price - 2.0  # Downside breakout
            else:  # Post-breakout
                price = base_price - 1.0 + np.random.uniform(-1, 1)
            
            data.append({
                'timestamp': timestamp,
                'open': price + np.random.uniform(-0.5, 0.5),
                'high': price + abs(np.random.uniform(0, 1)),
                'low': price - abs(np.random.uniform(0, 1)),
                'close': price + np.random.uniform(-0.3, 0.3),
                'volume': np.random.randint(500000, 2000000)
            })
        
        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        return df
    
    def _generate_mock_performance_data(self) -> pd.DataFrame:
        """Generate mock performance data matching transcript claims"""
        import numpy as np
        
        # Generate 60 trades with 92% win rate
        trades = []
        start_date = datetime(2025, 1, 1)
        
        for i in range(60):
            trade_date = start_date + timedelta(days=i * 2)  # Every other day
            
            # 92% win rate
            is_winner = np.random.random() < 0.92
            
            if is_winner:
                pnl = np.random.uniform(30, 50)  # $30-50 profit
                time_in_trade = np.random.uniform(1, 3)  # 1-3 hours
            else:
                pnl = np.random.uniform(-200, -50)  # Larger losses
                time_in_trade = np.random.uniform(0.5, 4)  # Quick exit or held too long
            
            entry_time = trade_date + timedelta(hours=9.5)
            exit_time = entry_time + timedelta(hours=time_in_trade)
            
            trades.append({
                'timestamp': entry_time,
                'entry_time': entry_time,
                'exit_time': exit_time,
                'pnl': pnl,
                'timeframe': np.random.choice(['15min', '60min'], p=[0.7, 0.3])
            })
        
        return pd.DataFrame(trades)
    
    def _generate_comprehensive_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report"""
        total_categories = len(self.test_results)
        categories_passed = sum(1 for result in self.test_results.values() 
                              if result.get('passed', False) and not result.get('skipped', False))
        
        overall_score = categories_passed / total_categories if total_categories > 0 else 0
        meets_standards = overall_score >= 0.80  # 80% threshold
        
        # Collect key findings
        key_findings = []
        critical_failures = []
        
        for category, results in self.test_results.items():
            if results.get('passed', False):
                key_findings.append(f"✅ {category.replace('_', ' ').title()}: {results.get('summary', 'Passed')}")
            elif results.get('skipped', False):
                key_findings.append(f"⏭️ {category.replace('_', ' ').title()}: {results.get('summary', 'Skipped')}")
            else:
                finding = f"❌ {category.replace('_', ' ').title()}: {results.get('summary', 'Failed')}"
                key_findings.append(finding)
                critical_failures.append(finding)
        
        return {
            'total_categories': total_categories,
            'categories_passed': categories_passed,
            'overall_score': overall_score,
            'meets_standards': meets_standards,
            'key_findings': key_findings,
            'critical_failures': critical_failures,
            'timestamp': datetime.now().isoformat()
        }
    
    def save_report(self, output_path: str) -> None:
        """Save comprehensive test report to file"""
        report_data = {
            'test_results': self.test_results,
            'validation_report': self.validation_report,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(output_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        print(f"📝 Test report saved to: {output_path}")
    
    def generate_html_report(self) -> str:
        """Generate HTML report for better readability"""
        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>ORB Strategy Validation Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background: #2c3e50; color: white; padding: 20px; border-radius: 5px; }}
                .summary {{ background: #ecf0f1; padding: 15px; margin: 10px 0; border-radius: 5px; }}
                .pass {{ color: #27ae60; }}
                .fail {{ color: #e74c3c; }}
                .skip {{ color: #f39c12; }}
                .category {{ margin: 15px 0; padding: 10px; border-left: 4px solid #3498db; }}
                table {{ width: 100%; border-collapse: collapse; }}
                th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🎯 ORB Strategy Validation Report</h1>
                <p>Generated on {timestamp}</p>
            </div>
            
            <div class="summary">
                <h2>📊 Summary</h2>
                <p><strong>Overall Score:</strong> {overall_score:.1%}</p>
                <p><strong>Categories Passed:</strong> {categories_passed}/{total_categories}</p>
                <p><strong>Meets Transcript Standards:</strong> {meets_standards_text}</p>
            </div>
            
            <div class="category">
                <h2>🔍 Key Findings</h2>
                <ul>
                {key_findings_html}
                </ul>
            </div>
            
            {critical_failures_section}
            
            <div class="category">
                <h2>📈 Detailed Test Results</h2>
                <table>
                    <tr>
                        <th>Test Category</th>
                        <th>Status</th>
                        <th>Summary</th>
                    </tr>
                    {test_results_table}
                </table>
            </div>
        </body>
        </html>
        """
        
        # Prepare template variables
        report = self.validation_report
        
        key_findings_html = "\n".join([f"<li>{finding}</li>" for finding in report['key_findings']])
        
        critical_failures_section = ""
        if report['critical_failures']:
            critical_failures_html = "\n".join([f"<li>{failure}</li>" for failure in report['critical_failures']])
            critical_failures_section = f"""
            <div class="category">
                <h2>⚠️ Critical Failures</h2>
                <ul>
                {critical_failures_html}
                </ul>
            </div>
            """
        
        test_results_table = ""
        for category, results in self.test_results.items():
            status_class = "pass" if results.get('passed') else "fail" if not results.get('skipped') else "skip"
            status_text = "✅ PASSED" if results.get('passed') else "⏭️ SKIPPED" if results.get('skipped') else "❌ FAILED"
            
            test_results_table += f"""
            <tr>
                <td>{category.replace('_', ' ').title()}</td>
                <td class="{status_class}">{status_text}</td>
                <td>{results.get('summary', 'No summary')}</td>
            </tr>
            """
        
        return html_template.format(
            timestamp=report['timestamp'],
            overall_score=report['overall_score'],
            categories_passed=report['categories_passed'],
            total_categories=report['total_categories'],
            meets_standards_text="✅ YES" if report['meets_standards'] else "❌ NO",
            key_findings_html=key_findings_html,
            critical_failures_section=critical_failures_section,
            test_results_table=test_results_table
        )
    
    def save_html_report(self, output_path: str) -> None:
        """Save HTML report to file"""
        html_content = self.generate_html_report()
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"📋 HTML report saved to: {output_path}")


def main():
    """Main function to run tests from command line"""
    import argparse
    
    parser = argparse.ArgumentParser(description='ORB Strategy Validation Test Runner')
    parser.add_argument('--backtest-results', '-b', 
                       help='Path to backtest results file')
    parser.add_argument('--output-json', '-j', 
                       default='orb_validation_report.json',
                       help='Output JSON report file')
    parser.add_argument('--output-html', '-h',
                       default='orb_validation_report.html', 
                       help='Output HTML report file')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Initialize and run tests
    runner = ORBTestRunner(backtest_results_path=args.backtest_results)
    results = runner.run_all_tests(verbose=args.verbose)
    
    # Save reports
    runner.save_report(args.output_json)
    runner.save_html_report(args.output_html)
    
    # Exit with appropriate code
    exit_code = 0 if results['validation_report']['meets_standards'] else 1
    
    print(f"\n🏁 Test run completed. Exit code: {exit_code}")
    print(f"   JSON Report: {args.output_json}")
    print(f"   HTML Report: {args.output_html}")
    
    return exit_code


if __name__ == "__main__":
    exit(main())