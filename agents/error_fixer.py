#!/usr/bin/env python3
"""
Error Fixer Agent
Automatically fixes compilation and runtime errors in Lumibot strategies
"""

import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv not available, try manual .env loading
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value


class ErrorFixer:
    def __init__(self):
        # Try to get API keys for different providers
        self.openai_key = os.environ.get('OPENAI_API_KEY')
        self.google_key = os.environ.get('GOOGLE_API_KEY')
        
        # Initialize clients based on available keys
        self.openai_client = None
        self.google_client = None
        
        if self.openai_key:
            from openai import OpenAI
            self.openai_client = OpenAI(api_key=self.openai_key)
        
        if self.google_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.google_key)
                self.google_client = genai.GenerativeModel('gemini-1.5-flash')
            except ImportError:
                print("Warning: google-generativeai not installed. Install with: pip install google-generativeai")
        
        if not self.openai_client and not self.google_client:
            raise ValueError("Either OPENAI_API_KEY or GOOGLE_API_KEY environment variable required")

    def chat_completion(self, content: str, system_prompt: str) -> Optional[str]:
        """Modern chat completion using available provider"""
        
        # Prefer Gemini if available (since it's configured as main model)
        if self.google_client:
            try:
                prompt = f"{system_prompt}\n\nUser: {content}"
                response = self.google_client.generate_content(prompt)
                return response.text
            except Exception as e:
                print(f"Gemini API error: {e}")
                if not self.openai_client:
                    return None
        
        # Fallback to OpenAI
        if self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content}
                    ],
                    temperature=0.1,  # Very low temperature for fixing errors
                    max_tokens=4000
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"OpenAI API error: {e}")
                return None
        
        return None

    def test_strategy_syntax(self, strategy_file: Path) -> Tuple[bool, str]:
        """Test if strategy file has syntax errors"""
        try:
            with open(strategy_file, 'r', encoding='utf-8') as f:
                code = f.read()
            
            # Try to compile the code
            compile(code, str(strategy_file), 'exec')
            return True, "No syntax errors"
        except SyntaxError as e:
            return False, f"SyntaxError: {e.msg} at line {e.lineno}"
        except Exception as e:
            return False, f"Compilation error: {str(e)}"

    def test_strategy_import(self, strategy_file: Path) -> Tuple[bool, str]:
        """Test if strategy file can be imported"""
        try:
            # Add strategy directory to sys.path temporarily
            strategy_dir = strategy_file.parent
            if str(strategy_dir) not in sys.path:
                sys.path.insert(0, str(strategy_dir))
            
            # Try to import the strategy module
            spec = __import__('importlib.util').util.spec_from_file_location(
                "test_strategy", strategy_file
            )
            if spec and spec.loader:
                module = __import__('importlib.util').util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return True, "Import successful"
            else:
                return False, "Could not create module spec"
        except Exception as e:
            error_msg = traceback.format_exc()
            return False, error_msg
        finally:
            # Clean up sys.path
            if str(strategy_dir) in sys.path:
                sys.path.remove(str(strategy_dir))

    def test_strategy_execution(self, strategy_file: Path, spec_file: Path) -> Tuple[bool, str]:
        """Test if strategy can execute a basic backtest"""
        try:
            # Run the strategy with a simple test
            cmd = [
                sys.executable, 
                str(Path(__file__).parent / "runner.py"),
                "--spec", str(spec_file),
                "--demo",
                "--symbol", "SPY"
            ]
            
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=60,  # 1 minute timeout
                cwd=strategy_file.parent.parent.parent
            )
            
            if result.returncode == 0:
                return True, "Execution successful"
            else:
                return False, f"Execution failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        except subprocess.TimeoutExpired:
            return False, "Execution timeout (60s)"
        except Exception as e:
            return False, f"Execution error: {str(e)}"

    def fix_strategy_errors(self, strategy_file: Path, error_message: str, 
                           error_type: str = "unknown") -> Optional[str]:
        """Fix strategy errors using AI"""
        
        try:
            with open(strategy_file, 'r', encoding='utf-8') as f:
                current_code = f.read()
        except Exception as e:
            print(f"Could not read strategy file: {e}")
            return None

        system_prompt = f"""You are an expert Lumibot strategy debugger. Fix the {error_type} error in this trading strategy code.

Common Lumibot Issues to Check:
1. Import statements - ensure all required modules are imported
2. Lumibot API usage - use correct method names and parameters
3. Data access - proper historical data fetching and indicator calculations
4. Order management - correct order creation and position tracking
5. Variable initialization - ensure all variables are properly initialized
6. Indicator usage - proper setup and calculation of technical indicators
7. Asset handling - correct Asset object usage
8. Error handling - add try/catch blocks for data access
9. Data type issues - ensure proper data type conversions
10. Missing method implementations - implement required Strategy methods

For Lumibot specifically:
- Use self.get_last_price(asset) for current prices
- Use self.create_order(asset, quantity, side) for orders
- Use self.get_portfolio_value() for account value
- Use self.cash for available cash
- Indicators should be initialized in initialize() method
- Data fetching with self.get_historical_data()

Return ONLY the corrected complete Python code - no explanations or markdown formatting."""

        user_content = f"""Fix this Lumibot strategy that has {error_type} errors:

ERROR MESSAGE:
{error_message}

CURRENT CODE:
{current_code}

Provide the complete corrected code."""

        return self.chat_completion(user_content, system_prompt)

    def auto_fix_strategy(self, slug: str, max_iterations: int = 3) -> bool:
        """Automatically detect and fix strategy errors"""
        
        print(f"Auto-fixing strategy: {slug}")
        
        strategy_dir = Path("strategies") / slug
        strategy_file = strategy_dir / "lumibot_strategy.py"
        spec_file = strategy_dir / "strategy_spec.json"
        
        if not strategy_file.exists():
            print(f"Strategy file not found: {strategy_file}")
            return False
        
        if not spec_file.exists():
            print(f"Spec file not found: {spec_file}")
            return False

        for iteration in range(max_iterations):
            print(f"Fix iteration {iteration + 1}/{max_iterations}")
            
            # Test syntax
            syntax_ok, syntax_msg = self.test_strategy_syntax(strategy_file)
            if not syntax_ok:
                print(f"Syntax error detected: {syntax_msg}")
                fixed_code = self.fix_strategy_errors(strategy_file, syntax_msg, "syntax")
                if fixed_code:
                    # Clean up any markdown formatting
                    if fixed_code.startswith('```python'):
                        fixed_code = fixed_code[9:]
                    if fixed_code.endswith('```'):
                        fixed_code = fixed_code[:-3]
                    
                    with open(strategy_file, 'w', encoding='utf-8') as f:
                        f.write(fixed_code.strip() + "\n")
                    print("Applied syntax fix")
                    continue
                else:
                    print("Failed to generate syntax fix")
                    return False
            
            # Test imports
            import_ok, import_msg = self.test_strategy_import(strategy_file)
            if not import_ok:
                print(f"Import error detected: {import_msg}")
                fixed_code = self.fix_strategy_errors(strategy_file, import_msg, "import")
                if fixed_code:
                    # Clean up any markdown formatting
                    if fixed_code.startswith('```python'):
                        fixed_code = fixed_code[9:]
                    if fixed_code.endswith('```'):
                        fixed_code = fixed_code[:-3]
                    
                    with open(strategy_file, 'w', encoding='utf-8') as f:
                        f.write(fixed_code.strip() + "\n")
                    print("Applied import fix")
                    continue
                else:
                    print("Failed to generate import fix")
                    return False
            
            # Test execution
            exec_ok, exec_msg = self.test_strategy_execution(strategy_file, spec_file)
            if not exec_ok:
                print(f"Execution error detected: {exec_msg}")
                fixed_code = self.fix_strategy_errors(strategy_file, exec_msg, "execution")
                if fixed_code:
                    # Clean up any markdown formatting
                    if fixed_code.startswith('```python'):
                        fixed_code = fixed_code[9:]
                    if fixed_code.endswith('```'):
                        fixed_code = fixed_code[:-3]
                    
                    with open(strategy_file, 'w', encoding='utf-8') as f:
                        f.write(fixed_code.strip() + "\n")
                    print("Applied execution fix")
                    continue
                else:
                    print("Failed to generate execution fix")
                    return False
            
            # If we get here, all tests passed
            print(f"Strategy {slug} is working correctly after {iteration + 1} iterations")
            return True
        
        print(f"Failed to fix strategy {slug} after {max_iterations} iterations")
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Fix Lumibot strategy errors")
    parser.add_argument("--slug", required=True, help="Strategy slug to fix")
    parser.add_argument("--max-iterations", type=int, default=3, help="Maximum fix iterations")
    parser.add_argument("--test-only", action="store_true", help="Only test, don't fix")
    
    args = parser.parse_args()
    
    fixer = ErrorFixer()
    
    if args.test_only:
        # Test mode
        strategy_dir = Path("strategies") / args.slug
        strategy_file = strategy_dir / "lumibot_strategy.py"
        spec_file = strategy_dir / "strategy_spec.json"
        
        print(f"Testing strategy: {args.slug}")
        
        syntax_ok, syntax_msg = fixer.test_strategy_syntax(strategy_file)
        print(f"Syntax test: {'PASS' if syntax_ok else 'FAIL'} - {syntax_msg}")
        
        import_ok, import_msg = fixer.test_strategy_import(strategy_file)
        print(f"Import test: {'PASS' if import_ok else 'FAIL'} - {import_msg}")
        
        exec_ok, exec_msg = fixer.test_strategy_execution(strategy_file, spec_file)
        print(f"Execution test: {'PASS' if exec_ok else 'FAIL'} - {exec_msg}")
        
        return 0 if (syntax_ok and import_ok and exec_ok) else 1
    else:
        # Fix mode
        success = fixer.auto_fix_strategy(args.slug, args.max_iterations)
        return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
