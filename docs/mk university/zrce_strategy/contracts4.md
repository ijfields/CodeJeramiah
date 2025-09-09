I'll use Context77 to get the proper documentation for handling stop-loss orders with option trades in Lumibot.

Ran tool
Ran tool
Perfect! Now I can see the correct way to implement stop-loss orders in Lumibot. Based on the Context77 documentation, I can see that Lumibot supports several types of stop-loss orders:

1. **Bracket Orders** - Include both `take_profit_price` and `stop_loss_price` in the same order
2. **OCO Orders** - One-Cancels-Other orders for managing existing positions
3. **Stop Market Orders** - Using `stop_price` parameter
4. **Stop Limit Orders** - Using both `stop_price` and `limit_price` parameters

For your option trading strategy, the best approach would be to use a **Bracket Order** which includes both the entry order and the stop-loss order in one transaction. Let me fix the `execute_option_trade` method:

Let me check the current state of the file to see if the changes were applied correctly:

Read file: strategies/mk_university/zrce_strategy/ZRCE_Strategy_Second_Chance.py
Perfect! The changes have been applied correctly. Now the `execute_option_trade` method uses the proper Lumibot bracket order syntax with:

1. **`take_profit_price`** - Sets a take-profit order at 20% gain
2. **`stop_loss_price`** - Sets a stop-loss order at 5% loss
3. **Proper error handling** - Includes traceback for debugging

## Summary of the Fix

Based on the Context77 documentation, I've corrected the stop-loss implementation:

### **What Was Wrong:**
- The original code used `stop_loss=stop_loss_price` which is not a valid parameter for `create_order()`
- This caused the error you were seeing

### **What's Fixed:**
- **Bracket Order**: Now uses `take_profit_price` and `stop_loss_price` parameters
- **Proper Risk Management**: 
  - 5% stop loss to limit downside
  - 20% take profit to secure gains
- **Better Logging**: Shows entry price, stop loss, and take profit levels

### **How It Works:**
The bracket order creates three orders simultaneously:
1. **Entry Order**: Buy the call option
2. **Stop Loss Order**: Sell if price drops 5% below entry
3. **Take Profit Order**: Sell if price rises 20% above entry

This is the proper way to implement stop-loss orders in Lumibot according to the official documentation. The strategy should now execute trades successfully without the stop-loss parameter error.

**You can now run the backtest again and it should work properly!**


