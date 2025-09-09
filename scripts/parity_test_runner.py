#!/usr/bin/env python3
"""
Parity Test Runner for ZRCE Gemini Strategy

This script automates the process of running backtests for a list of known,
high-quality setup dates to validate the strategy's performance.
"""

import os
import sys
import pandas as pd
import subprocess
from datetime import datetime

# -- Path Hack --
# Add the project root to the path to allow importing the strategy
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
# -- End Path Hack --

# --- Configuration ---
KNOWN_SETUPS_CSV = os.path.join(project_root, "docs", "mk university", "zrce_strategy", "known_setup_dates.csv")
DEBUG_SCRIPT_PATH = os.path.join(project_root, "docs", "mk university", "zrce_strategy", "debug_zrce_pattern_detection.py")
LOG_DIR = os.path.join(project_root, "logs", "parity_runs")
PYTHON_EXECUTABLE = sys.executable # Use the same python that is running this script

def run_parity_tests():
    """
    Reads known setup dates, filters for A+ setups, and runs a debug
    backtest for each date.
    """
    print("--- Starting ZRCE Gemini Parity Test Runner ---")

    # 1. Create log directory
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"Logs will be saved in: {LOG_DIR}")

    # 2. Read and filter known setups
    try:
        df = pd.read_csv(KNOWN_SETUPS_CSV)
        # Corrected column name from 'Grade' to 'grade'
        a_plus_setups = df[df['grade'] == 'A+']
        if a_plus_setups.empty:
            print("No 'A+' grade setups found in the CSV file. Exiting.")
            return
        print(f"Found {len(a_plus_setups)} 'A+' setups to test.")
    except FileNotFoundError:
        print(f"Error: Could not find the known setups file at {KNOWN_SETUPS_CSV}")
        return

    # 3. Loop and run backtests
    for index, row in a_plus_setups.iterrows():
        # Corrected column name from 'Date' to 'date'
        trade_date_str = row['date']
        try:
            # Reformat date from YYYY-MM-DD to YYYY-MM-DD (or handle other formats if needed)
            trade_date = datetime.strptime(trade_date_str, '%Y-%m-%d').strftime('%Y-%m-%d')
            print(f"\n--- Running test for date: {trade_date} ---")

            log_file_path = os.path.join(LOG_DIR, f"{trade_date}.log")
            
            command = [
                PYTHON_EXECUTABLE,
                DEBUG_SCRIPT_PATH,
                "--date",
                trade_date
            ]

            # Execute the debug script as a subprocess
            with open(log_file_path, "w") as log_file:
                process = subprocess.run(
                    command,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True
                )
            
            if process.returncode == 0:
                print(f"Successfully completed test for {trade_date}. See log for details.")
            else:
                print(f"ERROR: Test for {trade_date} failed with return code {process.returncode}.")
                print(f"  Check the log file for details: {log_file_path}")

        except Exception as e:
            print(f"An unexpected error occurred while processing date {trade_date_str}: {e}")

    print("\n--- Parity testing complete. ---")

if __name__ == "__main__":
    run_parity_tests()
