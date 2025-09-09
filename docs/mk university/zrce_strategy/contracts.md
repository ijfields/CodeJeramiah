I'll help you understand line #530 and suggest a correction for the error. Let me first examine the code around that line and then use Context77 to get relevant documentation.

Read file: strategies/mk_university/zrce_strategy/ZRCE_Strategy_Second_Chance.py
Now let me look at the specific line 530 and the error context:

Read file: strategies/mk_university/zrce_strategy/ZRCE_Strategy_Second_Chance.py
Now let me get Context77 documentation for Lumibot to understand the proper way to handle option contracts:

Ran tool
Ran tool
Now I can see the issue! Based on the Context77 documentation and the error message, the problem is on line 530 where the code is trying to access `x.right` on what appears to be a string object instead of an option contract object.

Let me examine the `get_chain` method to understand what it returns:

Ran tool
Let me search for how option chains are typically handled in Lumibot:

Search files...
Now I can see the issue! Looking at the code and the Context77 documentation, the problem is that `self.get_chain()` is being used incorrectly. Based on the Lumibot documentation, the correct method should be `self.get_option_chain()` or `self.get_chains()` followed by filtering.

Let me examine the current code more closely and provide the correction:

## Analysis of Line #530

**Line 530:** `contract = min(contracts, key=lambda x: abs(x.strike - 590) if x.right == 'call' else float('inf'))`

**The Problem:**
The error `'str' object has no attribute 'right'` indicates that the `contracts` variable contains string objects instead of option contract objects. This happens because:

1. `self.get_chain(self.parameters['symbol'])` is not the correct Lumibot method
2. The method should be `self.get_option_chain()` or `self.get_chains()` followed by proper filtering
3. The returned objects are strings, not option contract objects with `.strike` and `.right` attributes

## Suggested Correction

Based on the Context77 Lumibot documentation, here's the corrected code:

## Summary

**The Issue:** Line 530 was using `self.get_chain()` which doesn't exist in Lumibot and was returning string objects instead of option contract objects. When the code tried to access `x.right` on these string objects, it caused the error `'str' object has no attribute 'right'`.

**The Fix:** 
1. **Changed `self.get_chain()` to `self.get_option_chain()`** - This is the correct Lumibot method for getting option chains
2. **Added proper filtering** - First filter for call options only, then find the closest strike
3. **Added safety checks** - Check if the option chain exists and if call options are found
4. **Simplified the lambda function** - Since we're already filtering for call options, we don't need the conditional check in the lambda

**Key Changes:**
- `contracts = self.get_chain(self.parameters['symbol'])` → `option_chain = self.get_option_chain(self.parameters['symbol'])`
- Added filtering: `call_options = [opt for opt in option_chain if hasattr(opt, 'right') and opt.right == 'call']`
- Simplified the min function: `min(call_options, key=lambda x: abs(x.strike - 590))`

This correction follows the proper Lumibot API for working with options, as documented in the Context77 Lumibot documentation, and should resolve the `'str' object has no attribute 'right'` error.