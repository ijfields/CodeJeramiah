#!/usr/bin/env python3
"""
ThinkOrSwim (TOS) Script to Python Converter

Converts TOS ThinkScript code to Python for use with:
- Lumibot trading strategies
- Pandas/NumPy data analysis
- Custom indicators and scanners
- Backtesting frameworks

Usage:
    python tools/tos_to_python_converter.py --input tos_script.txt --output converted_script.py
    
Or paste TOS script directly into the convert_tos_script() function below.
"""

import re
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

class TOSScriptConverter:
    """
    Converts ThinkOrSwim ThinkScript to Python
    """
    
    def __init__(self):
        # TOS function mappings to Python/Pandas equivalents
        self.function_mappings = {
            # Math functions
            'AbsValue': 'abs',
            'Max': 'max',
            'Min': 'min',
            'Round': 'round',
            'Sqrt': 'np.sqrt',
            'Power': 'np.power',
            'Log': 'np.log',
            'Exp': 'np.exp',
            
            # Statistical functions
            'Average': 'df.rolling({}).mean()',
            'Sum': 'df.rolling({}).sum()',
            'StDev': 'df.rolling({}).std()',
            'Highest': 'df.rolling({}).max()',
            'Lowest': 'df.rolling({}).min()',
            
            # Technical indicators
            'SimpleMovingAvg': 'df.rolling({}).mean()',
            'ExpAverage': 'df.ewm(span={}).mean()',
            'WildersAverage': 'df.ewm(alpha=1/{}).mean()',
            
            # Price references
            'open': 'df["open"]',
            'high': 'df["high"]', 
            'low': 'df["low"]',
            'close': 'df["close"]',
            'volume': 'df["volume"]',
            'hl2': '(df["high"] + df["low"]) / 2',
            'hlc3': '(df["high"] + df["low"] + df["close"]) / 3',
            'ohlc4': '(df["open"] + df["high"] + df["low"] + df["close"]) / 4',
            
            # Logical operators
            'and': 'and',
            'or': 'or',
            'not': 'not',
            
            # Comparison operators  
            'is greater than': '>',
            'is less than': '<',
            'is greater than or equal to': '>=',
            'is less than or equal to': '<=',
            'is equal to': '==',
            'is not equal to': '!=',
            
            # Reference functions
            'reference': 'df.shift({})',
            'GetValue': 'df.shift({})',
            
            # Boolean functions
            'yes': 'True',
            'no': 'False',
        }
        
        # TOS keywords that need special handling
        self.special_keywords = {
            'input': 'parameter',
            'def': 'def calculate',
            'plot': 'return',
            'declare': '# declare',
            'script': '# script',
        }
    
    def convert_tos_script(self, tos_code: str) -> str:
        """
        Main conversion function
        """
        lines = tos_code.strip().split('\n')
        converted_lines = []
        
        # Add standard imports
        converted_lines.extend([
            "import pandas as pd",
            "import numpy as np",
            "from typing import Optional, Union",
            "",
            "def tos_indicator(df: pd.DataFrame, **kwargs):",
            '    """',
            '    Converted TOS ThinkScript indicator',
            '    """',
        ])
        
        # Process each line
        for line in lines:
            converted_line = self.convert_line(line)
            if converted_line:
                converted_lines.append(f"    {converted_line}")
        
        # Add return statement if not present
        if not any('return' in line for line in converted_lines[-5:]):
            converted_lines.append("    return df  # Return modified dataframe")
        
        return '\n'.join(converted_lines)
    
    def convert_line(self, line: str) -> Optional[str]:
        """
        Convert a single line of TOS script
        """
        line = line.strip()
        
        # Skip empty lines and comments
        if not line or line.startswith('#'):
            return line
        
        # Handle input declarations
        if line.startswith('input '):
            return self.convert_input_declaration(line)
        
        # Handle variable declarations with def
        if ' = ' in line and not line.startswith('def '):
            return self.convert_variable_assignment(line)
        
        # Handle plot statements
        if line.startswith('plot '):
            return self.convert_plot_statement(line)
        
        # Handle conditional statements
        if 'if ' in line:
            return self.convert_conditional(line)
        
        # Convert functions and operators
        converted = line
        for tos_func, python_func in self.function_mappings.items():
            converted = re.sub(r'\b' + tos_func + r'\b', python_func, converted)
        
        return converted
    
    def convert_input_declaration(self, line: str) -> str:
        """
        Convert TOS input declarations to Python parameters
        """
        # Example: input length = 20;
        match = re.match(r'input\s+(\w+)\s*=\s*([^;]+);?', line)
        if match:
            var_name, default_value = match.groups()
            return f"{var_name} = kwargs.get('{var_name}', {default_value.strip()})"
        return f"# {line}"
    
    def convert_variable_assignment(self, line: str) -> str:
        """
        Convert variable assignments
        """
        # Remove semicolons
        line = line.rstrip(';')
        
        # Handle TOS reference syntax like [1], [2] etc
        line = re.sub(r'\[(\d+)\]', r'.shift(\1)', line)
        
        # Convert TOS functions to pandas equivalents
        for tos_func, pandas_func in self.function_mappings.items():
            if '{}' in pandas_func:
                # Functions that need parameters
                pattern = f'{tos_func}\\((.*?)\\)'
                def replace_func(match):
                    params = match.group(1)
                    return pandas_func.format(params)
                line = re.sub(pattern, replace_func, line)
            else:
                line = re.sub(r'\b' + tos_func + r'\b', pandas_func, line)
        
        return line
    
    def convert_plot_statement(self, line: str) -> str:
        """
        Convert TOS plot statements
        """
        # Example: plot SMA = SimpleMovingAvg(close, length);
        match = re.match(r'plot\s+(\w+)\s*=\s*([^;]+);?', line)
        if match:
            plot_name, expression = match.groups()
            converted_expr = self.convert_variable_assignment(f"temp = {expression}")
            return f"df['{plot_name}'] = {converted_expr.split(' = ', 1)[1]}"
        return f"# {line}"
    
    def convert_conditional(self, line: str) -> str:
        """
        Convert conditional statements
        """
        # Simple if statement conversion
        line = line.replace(' then ', ':')
        line = line.replace(' else ', 'else:')
        
        # Convert TOS comparison operators
        for tos_op, python_op in self.function_mappings.items():
            if 'is ' in tos_op or ' than' in tos_op:
                line = line.replace(tos_op, python_op)
        
        return line
    
    def generate_lumibot_indicator(self, tos_code: str, indicator_name: str) -> str:
        """
        Generate a complete Lumibot-compatible indicator
        """
        converted_code = self.convert_tos_script(tos_code)
        
        lumibot_template = f'''#!/usr/bin/env python3
"""
{indicator_name} - Converted from TOS ThinkScript

Usage in Lumibot Strategy:
    from libs.indicators.{indicator_name.lower()} import {indicator_name}
    
    # In your strategy's on_trading_iteration():
    bars = self.get_historical_prices(asset, 100, "1D")
    indicator_data = {indicator_name}(bars.df)
"""

{converted_code}

class {indicator_name}:
    """
    Lumibot-compatible wrapper for the TOS indicator
    """
    
    @staticmethod
    def calculate(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Calculate indicator values
        
        Args:
            df: OHLCV DataFrame
            **kwargs: Indicator parameters
            
        Returns:
            DataFrame with indicator columns added
        """
        return tos_indicator(df, **kwargs)
    
    @staticmethod
    def get_latest_value(df: pd.DataFrame, column: str = None, **kwargs) -> float:
        """
        Get the most recent indicator value
        
        Args:
            df: OHLCV DataFrame
            column: Specific indicator column (if multiple)
            **kwargs: Indicator parameters
            
        Returns:
            Latest indicator value
        """
        result_df = tos_indicator(df, **kwargs)
        
        if column and column in result_df.columns:
            return result_df[column].iloc[-1]
        
        # Return the last calculated column (excluding OHLCV)
        indicator_columns = [col for col in result_df.columns 
                           if col not in ['open', 'high', 'low', 'close', 'volume']]
        if indicator_columns:
            return result_df[indicator_columns[-1]].iloc[-1]
        
        return None

# Convenience function for direct use
def {indicator_name.lower()}(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    Direct function call for the indicator
    """
    return {indicator_name}.calculate(df, **kwargs)
'''
        return lumibot_template

def convert_tos_file(input_file: str, output_file: str, indicator_name: str = None):
    """
    Convert TOS script file to Python
    """
    converter = TOSScriptConverter()
    
    # Read TOS script
    with open(input_file, 'r') as f:
        tos_code = f.read()
    
    # Generate indicator name from filename if not provided
    if not indicator_name:
        indicator_name = Path(input_file).stem.replace('_', ' ').title().replace(' ', '')
    
    # Convert to Python
    python_code = converter.generate_lumibot_indicator(tos_code, indicator_name)
    
    # Write converted code
    with open(output_file, 'w') as f:
        f.write(python_code)
    
    print(f"✅ Converted {input_file} -> {output_file}")
    print(f"📊 Indicator name: {indicator_name}")

def main():
    """
    Command line interface
    """
    parser = argparse.ArgumentParser(description='Convert TOS ThinkScript to Python')
    parser.add_argument('--input', '-i', help='Input TOS script file')
    parser.add_argument('--output', '-o', help='Output Python file')
    parser.add_argument('--name', '-n', help='Indicator class name')
    
    args = parser.parse_args()
    
    if args.input and args.output:
        convert_tos_file(args.input, args.output, args.name)
    else:
        print("📝 TOS to Python Converter Ready")
        print("=" * 40)
        print("To convert a script:")
        print("1. Paste your TOS script below, or")
        print("2. Use: python tools/tos_to_python_converter.py -i input.txt -o output.py")
        print()
        print("Paste your TOS script here (press Ctrl+D when done):")
        
        try:
            import sys
            tos_code = sys.stdin.read()
            if tos_code.strip():
                converter = TOSScriptConverter()
                python_code = converter.convert_tos_script(tos_code)
                print("\n" + "="*50)
                print("CONVERTED PYTHON CODE:")
                print("="*50)
                print(python_code)
        except KeyboardInterrupt:
            print("\n👋 Conversion cancelled")

if __name__ == "__main__":
    main()