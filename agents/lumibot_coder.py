#!/usr/bin/env python3
"""
Enhanced Lumibot Coder Agent
Converts strategy descriptions into real working Lumibot strategy code
"""

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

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


class LumibotCoder:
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
                    temperature=0.3,  # Lower temperature for more consistent code
                    max_tokens=4000
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"OpenAI API error: {e}")
                return None
        
        return None

    def extract_dates_from_description(self, description: str) -> Dict[str, str]:
        """Extract date information from strategy description"""
        # Look for date patterns in the description
        date_patterns = [
            r'(\d{4}-\d{1,2}-\d{1,2})',  # YYYY-MM-DD
            r'(\d{1,2}/\d{1,2}/\d{4})',  # MM/DD/YYYY
            r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}',  # Month DD, YYYY
        ]
        
        dates_found = []
        for pattern in date_patterns:
            matches = re.findall(pattern, description, re.IGNORECASE)
            dates_found.extend(matches)
        
        # Default date range for testing (recent but not too recent)
        default_start = "2023-06-01"
        default_end = "2023-08-01"
        
        if len(dates_found) >= 2:
            return {"start": dates_found[0], "end": dates_found[1]}
        elif len(dates_found) == 1:
            return {"start": dates_found[0], "end": default_end}
        else:
            return {"start": default_start, "end": default_end}

    def generate_lumibot_strategy(self, strategy_description: str, spec_data: Dict[str, Any], 
                                 template_path: str = "docs/StrategyTempate.py") -> Optional[str]:
        """Generate complete Lumibot strategy code from description"""
        
        # Read the template
        try:
            with open(template_path, 'r', encoding='utf-8') as f:
                template_code = f.read()
        except FileNotFoundError:
            print(f"Template file not found: {template_path}")
            return None

        # Extract dates for backtesting
        dates = self.extract_dates_from_description(strategy_description)
        
        # Extract strategy name and slug
        strategy_name = spec_data.get("name", "Generated Strategy")
        slug = spec_data.get("slug", "generated_strategy")
        class_name = self._to_class_name(slug)
        
        system_prompt = """You are an expert Lumibot strategy developer. Convert trading strategy descriptions into complete, working Lumibot code.

Key Requirements:
1. Use the provided template as the base structure
2. Implement actual trading logic in initialize() and on_trading_iteration()
3. Include proper indicators (RSI, Bollinger Bands, Keltner Channels, etc.)
4. Implement entry/exit conditions from the description
5. Add risk management (stop losses, position sizing)
6. Use Lumibot's built-in methods (get_last_price, create_order, get_selling_order, etc.)
7. Include proper error handling
8. Set appropriate backtesting dates
9. Add parameters dictionary with strategy settings
10. Follow Lumibot best practices

CRITICAL LUMIBOT API RULES:
- NEVER use self.get_data() or self.register_data() - these methods don't exist
- Use self.get_historical_prices(asset, length, timestep) for historical data
- Access data via .df property: data.df.iloc[-1]
- Create assets with Asset("SYMBOL", asset_type="stock") not self.broker.get_asset()
- Check data exists before accessing: if data and len(data.df) > 0
- Set self.sleeptime and other parameters in initialize()
- Use correct timestep values: "minute", "5m", "15m", "30m", "60m", "day"

Return ONLY the complete Python code - no explanations or markdown."""

        user_content = f"""Convert this strategy description into working Lumibot code:

STRATEGY DESCRIPTION:
{strategy_description}

STRATEGY SPEC DATA:
{json.dumps(spec_data, indent=2)}

TEMPLATE CODE TO MODIFY:
{template_code}

BACKTESTING DATES:
Start: {dates['start']}
End: {dates['end']}

CLASS NAME: {class_name}
STRATEGY NAME: {strategy_name}

Generate complete Lumibot strategy code that implements the described trading logic."""

        return self.chat_completion(user_content, system_prompt)

    def _to_class_name(self, slug: str) -> str:
        """Convert slug to proper class name"""
        parts = [p for p in slug.replace("_", "-").split("-") if p]
        return "".join(s.capitalize() for s in parts) + "Strategy"

    def fix_strategy_errors(self, strategy_code: str, error_message: str) -> Optional[str]:
        """Fix compilation or runtime errors in strategy code"""
        
        system_prompt = """You are a Lumibot debugging expert. Fix errors in trading strategy code.

Key Areas to Check:
1. Import statements and dependencies
2. Lumibot API usage (correct method names and parameters)
3. Indicator calculations and data access
4. Order creation and management
5. Error handling and edge cases
6. Data type conversions
7. Variable scope and initialization

COMMON LUMIBOT MISTAKES TO FIX:
- Replace self.get_data() with self.get_historical_prices(asset, length, timestep)
- Replace self.register_data() calls (remove them - they don't exist)
- Replace self.broker.get_asset() with Asset("SYMBOL", asset_type="stock")
- Access data via .df property: data.df.iloc[-1]
- Check data exists: if data and len(data.df) > 0
- Set self.sleeptime in initialize() method

Return ONLY the corrected complete Python code - no explanations."""

        user_content = f"""Fix this Lumibot strategy code that has errors:

ERROR MESSAGE:
{error_message}

STRATEGY CODE:
{strategy_code}

Provide the corrected complete code."""

        return self.chat_completion(user_content, system_prompt)

    def enhance_strategy_stub(self, slug: str, strategy_description: str, spec_file: str) -> bool:
        """Main method to enhance a strategy stub with real implementation"""
        
        print(f"Enhancing Lumibot strategy for: {slug}")
        
        # Read spec file
        try:
            with open(spec_file, 'r', encoding='utf-8') as f:
                spec_data = json.load(f)
        except Exception as e:
            print(f"Error reading spec file: {e}")
            return False
        
        # Generate the strategy code
        print("Generating Lumibot strategy code...")
        strategy_code = self.generate_lumibot_strategy(strategy_description, spec_data)
        
        if not strategy_code:
            print("Failed to generate strategy code")
            return False
        
        # Save the enhanced strategy
        strategy_dir = Path("strategies") / slug
        strategy_file = strategy_dir / "lumibot_strategy.py"
        
        try:
            with open(strategy_file, 'w', encoding='utf-8') as f:
                f.write(strategy_code)
            print(f"Enhanced strategy saved: {strategy_file}")
            return True
        except Exception as e:
            print(f"Error saving strategy: {e}")
            return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate enhanced Lumibot strategy code")
    parser.add_argument("--slug", required=True, help="Strategy slug")
    parser.add_argument("--description-file", help="Path to strategy description file")
    parser.add_argument("--spec-file", help="Path to strategy spec JSON file")
    parser.add_argument("--fix-errors", help="Fix errors in existing strategy code")
    
    args = parser.parse_args()
    
    coder = LumibotCoder()
    
    if args.fix_errors:
        # Fix mode
        strategy_file = Path("strategies") / args.slug / "lumibot_strategy.py"
        if not strategy_file.exists():
            print(f"Strategy file not found: {strategy_file}")
            return 1
        
        with open(strategy_file, 'r', encoding='utf-8') as f:
            strategy_code = f.read()
        
        fixed_code = coder.fix_strategy_errors(strategy_code, args.fix_errors)
        if fixed_code:
            with open(strategy_file, 'w', encoding='utf-8') as f:
                f.write(fixed_code)
            print(f"Fixed strategy saved: {strategy_file}")
        else:
            print("Failed to fix strategy errors")
            return 1
    else:
        # Generate mode
        description_file = args.description_file or f"strategies/{args.slug}/strategy_description.txt"
        spec_file = args.spec_file or f"strategies/{args.slug}/strategy_spec.json"
        
        # Read description
        try:
            with open(description_file, 'r', encoding='utf-8') as f:
                description = f.read()
        except Exception as e:
            print(f"Error reading description file: {e}")
            return 1
        
        success = coder.enhance_strategy_stub(args.slug, description, spec_file)
        if not success:
            return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
