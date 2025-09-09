from __future__ import annotations

"""Lumibot Coder agent stub.

Translates a Strategy Spec into a Lumibot strategy class file.
"""

from pathlib import Path


def generate_strategy_file(target_path: Path, class_name: str, strategy_description: str = None, spec_file: str = None) -> bool:
    """Generate strategy file - enhanced with real implementation if description available"""
    
    # Try to use enhanced Lumibot Coder if description is available
    if strategy_description and spec_file:
        try:
            from agents.lumibot_coder import LumibotCoder
            coder = LumibotCoder()
            
            # Read spec data
            import json
            with open(spec_file, 'r', encoding='utf-8') as f:
                spec_data = json.load(f)
            
            # Generate enhanced strategy
            enhanced_code = coder.generate_lumibot_strategy(strategy_description, spec_data)
            if enhanced_code:
                # Clean up any markdown formatting
                if enhanced_code.startswith('```python'):
                    enhanced_code = enhanced_code[9:]
                if enhanced_code.endswith('```'):
                    enhanced_code = enhanced_code[:-3]
                
                target_path.write_text(enhanced_code.strip() + "\n", encoding="utf-8")
                print(f"Enhanced Lumibot strategy generated: {target_path}")
                return True
        except Exception as e:
            print(f"Enhanced generation failed, falling back to stub: {e}")
    
    # Fallback to simple stub
    code = f"""
try:
    from lumibot.strategies.strategy import Strategy
except Exception:  # lumibot may not be installed yet
    Strategy = object  # type: ignore


class {class_name}(Strategy):
    '''Auto-generated strategy stub.'''

    def initialize(self):
        pass

    def on_trading_iteration(self):
        pass
"""
    target_path.write_text(code.strip() + "\n", encoding="utf-8")
    print(f"Basic strategy stub generated: {target_path}")
    return False


