#!/usr/bin/env python3
"""
Run All Parity Tests - Python Version
- Reads known_setup_dates.csv
- Filters for A+ setups
- Runs the debug script for each A+ date
"""

import os
import subprocess
import pandas as pd
from datetime import datetime

def run_all_parity_tests():
    """
    Reads a CSV of trade setups, filters for A+ grades, and runs a debug
    script for each corresponding date.
    """
    csv_file = "docs/mk university/zrce_strategy/known_setup_dates.csv"
    debug_script = "docs/mk university/zrce_strategy/debug_zrce_pattern_detection.py"

    if not os.path.exists(csv_file):
        print(f"Error: Cannot find the CSV file at {csv_file}")
        return

    # Create a log file for the batch run
    log_dir = "logs/parity_tests"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, f"parity_test_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    print(f"Logging output to: {log_file_path}")

    try:
        df = pd.read_csv(csv_file)
        a_plus_setups = df[df['grade'] == 'A+']
        
        print("Found the following A+ setup dates to test:")
        print(a_plus_setups['date'].tolist())
        print("=============================================")

        with open(log_file_path, 'w') as log_file:
            for date in a_plus_setups['date']:
                print(f"Running parity test for: {date}")
                log_file.write(f"========== Running Parity Test for: {date} ==========\n")
                
                command = ["python", debug_script, "--date", date]
                
                # Using subprocess.run to execute the script
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    check=False  # Set to False to handle non-zero exit codes manually
                )
                
                # Write stdout and stderr to the log file
                log_file.write(result.stdout)
                if result.stderr:
                    log_file.write("\n--- STDERR ---\n")
                    log_file.write(result.stderr)
                
                log_file.write(f"========== Finished Test for: {date} ==========\n\n")
                print("---------------------------------------------")

        print(f"All parity tests completed. Results are in {log_file_path}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    run_all_parity_tests()
