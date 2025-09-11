import os
import sys
from datetime import datetime, timedelta


from lumibot.entities import Asset, TradingFee
from lumibot.strategies.strategy import Strategy

# Add the directory containing credentials.py to the Python path
credentials_dir = os.environ.get("CREDENTIALS_DIR")
if credentials_dir:
    sys.path.append(os.path.abspath(credentials_dir))

from credentials import IS_BACKTESTING, TRADIER_CONFIG, POLYGON_CONFIG

"""
Strategy Description

This strategy will sell call options on a stock that we own. The idea is that
we will be able to generate income from the call options, and if the stock
goes up, we will be able to profit from the stock going up.

use qqq and iwm 92 delta

"""


class OptionsCoveredCall(Strategy):
    parameters = {
        "symbol": "QQQ",
        "pct_call_out_of_money": 0.10,  # How far out of the money the call should be
        # How much of the portfolio should be in call options
        "pct_portfolio_in_calls": 0.02,
        "days_to_expiry": 60,  # How many days until the call option expires when we sell it
        # How many days before expiry to buy back the call
        "days_before_expiry_to_buy_back": 1,
    }

    def initialize(self):
        # The time to sleep between each trading iteration
        self.sleeptime = "1D"  # 1 minute = 1M, 1 hour = 1H,  1 day = 1D

    def on_trading_iteration(self):
        symbol = self.parameters["symbol"]
        pct_call_out_of_money = self.parameters["pct_call_out_of_money"]
        pct_portfolio_in_calls = self.parameters["pct_portfolio_in_calls"]
        days_to_expiry = self.parameters["days_to_expiry"]
        days_before_expiry_to_buy_back = self.parameters["days_before_expiry_to_buy_back"]

        # Get the current price of the underlying asset
        underlying_price = self.get_last_price(symbol)
        self.add_line(symbol, underlying_price, "blue")

        ############################################################
        # Buy the underlying asset
        ############################################################

        # Get the amount of cash we have
        cash = self.get_cash()

        # Calculate the quantity of the asset we can buy
        quantity = cash // underlying_price

        # If we have enough cash to buy at least one share, buy
        if quantity >= 1:
            # Create the order
            order = self.create_order(symbol, quantity, "buy")

            # Submit the order
            self.submit_order(order)

            # Add a marker to our chart for when we bought
            self.add_marker(f"Buy {symbol}", symbol="triangle-up",
                            value=underlying_price, color="green")

        ############################################################
        # When to buy back the calls
        ############################################################

        # Get all our positions
        positions = self.get_positions()

        # Check if we currently own any call contracts, if we don't, sell some
        own_calls = False
        for position in positions:
            if position.asset.asset_type == "option" and position.asset.right == "CALL":
                own_calls = True

                # Check if the call option is about to expire
                dt = self.get_datetime().date()
                if position.asset.expiration - dt < timedelta(days=days_before_expiry_to_buy_back):
                    # Get the price of the call option
                    call_price = self.get_last_price(position.asset)

                    # Calculate the quantity of the underlying that we need to sell
                    quantity = position.quantity * 100 * call_price // underlying_price

                    # Sell the underlying asset to get cash to buy back the call
                    order = self.create_order(symbol, abs(quantity), "sell")

                    # Submit the order
                    self.submit_order(order)

                    # Add a marker to our chart for when we bought
                    self.add_marker(f"Sell {symbol}", symbol="triangle-down",
                                    value=underlying_price, color="red")

                    # Sleep for 5 seconds to make sure the order goes through
                    self.sleep(5)

                    # If the call option is about to expire, buy it back
                    order = self.create_order(
                        position.asset, abs(position.quantity), "buy")
                    self.submit_order(order)

                    # Add a marker to our chart for when we bought
                    self.add_marker(
                        f"Buy {position.asset}", symbol="triangle-up", value=underlying_price, color="green")

                    # Sleep for 5 seconds to make sure the order goes through
                    self.sleep(5)

                break

        ############################################################
        # Sell the call options
        ############################################################

        # If we don't own any calls, buy some
        if not own_calls:
            # Get the current value of our portfolio
            portfolio_value = self.get_portfolio_value()

            # Get how much cash we should call into the calls
            cash_in_calls = portfolio_value * pct_portfolio_in_calls

            # Get the current datetime
            dt = self.get_datetime()

            # Get the day around when we want to buy the calls
            expiry_date_idea = dt + timedelta(days=days_to_expiry)

            # Get the options expiration date
            expiry_date = self.get_option_expiration_after_date(
                expiry_date_idea)

            # Get the strike price
            strike = underlying_price * (1 + pct_call_out_of_money)

            # Round the strike price to the nearest 5 dollars
            strike = round(strike / 5) * 5

            # Create the call asset
            call_asset = Asset(symbol, "option",
                               expiry_date, strike, "call")

            # Get the last price of the call
            call_price = self.get_last_price(call_asset)

            # We can't sell calls if we don't know the price (maybe it doesn't exist?)
            if call_price is None:
                return

            # Calculate the quantity of calls we can buy (100 shares per contract)
            calls_quantity = cash_in_calls / call_price // 100

            # Get the quantity of shares we own of the underlying
            position_underlying = self.get_position(symbol)
            quantity_underlying = position_underlying.quantity if position_underlying is not None else 0

            # Check to make sure that we are not selling more calls than shares we own of the underyling
            if (calls_quantity * 100) > quantity_underlying:
                calls_quantity = quantity_underlying // 100

            # If we should sell at least one call, sell
            if calls_quantity >= 1:
                # Create the order
                calls_order = self.create_order(
                    call_asset, calls_quantity, "sell")
                self.submit_order(calls_order)

                # Add a marker to our chart for when we bought
                self.add_marker(f"Sell Call at {call_asset}", symbol="triangle-down",
                                value=call_price, color="red", detail_text=f"Strike: {strike}")


if __name__ == "__main__":
    is_live = False

    if is_live:
        from credentials import INTERACTIVE_BROKERS_CONFIG
        from lumibot.brokers import InteractiveBrokers
        from lumibot.traders import Trader

        trader = Trader()

        broker = InteractiveBrokers(INTERACTIVE_BROKERS_CONFIG)
        strategy = OptionsCoveredCall(broker=broker)

        trader.add_strategy(strategy)
        strategy_executors = trader.run_all()

    else:
        from credentials import POLYGON_CONFIG
        from lumibot.backtesting import PolygonDataBacktesting

        # Backtest this strategy
        backtesting_start = datetime(2024, 1, 1)
        backtesting_end = datetime(2024, 6, 1)

        # 0.1% fee
        trading_fee = TradingFee(percent_fee=0.001)

        OptionsCoveredCall.backtest(
            PolygonDataBacktesting,
            backtesting_start,
            backtesting_end,
            benchmark_asset=f"QQQ",
            buy_trading_fees=[trading_fee],
            sell_trading_fees=[trading_fee],
            polygon_api_key=POLYGON_CONFIG["API_KEY"],
            polygon_has_paid_subscription=False,
        )
