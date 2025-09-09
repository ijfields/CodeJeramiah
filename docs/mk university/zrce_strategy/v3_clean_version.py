import os
import sys
import pandas as pd
from datetime import datetime, time
from lumibot.strategies import Strategy
from lumibot.entities import Asset

# Add the root directory to the path to import credentials
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from credentials import IS_BACKTESTING 