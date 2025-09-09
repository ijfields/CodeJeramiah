#!/usr/bin/env python3
"""
Test Polygon flat file data structure
"""
import subprocess
from pathlib import Path
import gzip
import pandas as pd

def test_polygon_download():
    """Test downloading a single day of stocks data"""
    
    # Try downloading a single day of stocks data from 2021
    cmd = [
        "python", "tools/download_polygon_flatfiles.py",
        "--mode", "boto3", 
        "--prefix", "us_stocks_sip/day/2021/03/31/",
        "--dest", "data/raw/polygon_flatfiles"
    ]
    
    print("Testing Polygon download for stocks on 2021-03-31")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        print(f"Return code: {result.returncode}")
        print(f"Stdout: {result.stdout}")
        if result.stderr:
            print(f"Stderr: {result.stderr}")
        
        if result.returncode == 0:
            print("SUCCESS: Download completed")
            # Check what was downloaded
            flatfiles_dir = Path("data/raw/polygon_flatfiles")
            for file in flatfiles_dir.rglob("*.csv.gz"):
                print(f"Downloaded: {file}")
                
                # Try to read first few lines
                try:
                    with gzip.open(file, 'rt') as f:
                        lines = []
                        for i, line in enumerate(f):
                            lines.append(line.strip())
                            if i >= 5:  # First 5 lines
                                break
                    
                    print(f"First few lines of {file.name}:")
                    for line in lines:
                        print(f"  {line}")
                    print()
                
                except Exception as e:
                    print(f"Error reading {file}: {e}")
        else:
            print("FAILED: Download failed")
    
    except subprocess.TimeoutExpired:
        print("TIMEOUT: Download timed out")
    except Exception as e:
        print(f"ERROR: {e}")

def test_alternative_prefix():
    """Test different prefix patterns"""
    prefixes = [
        "us_stocks_sip/day/",  # General stocks daily
        "us_stocks_sip/",      # All stocks SIP data
        "stocks/",             # Simple stocks path
        "us_equities_v1/",     # Alternative equities path
    ]
    
    for prefix in prefixes:
        print(f"\nTesting prefix: {prefix}")
        cmd = [
            "python", "tools/download_polygon_flatfiles.py",
            "--mode", "boto3",
            "--prefix", prefix,
            "--contains", "2021/03", 
            "--dest", "data/raw/polygon_flatfiles"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and "downloaded:" in result.stdout:
                print(f"✓ SUCCESS with prefix: {prefix}")
                print(result.stdout[:200])
                break
            else:
                print(f"✗ FAILED with prefix: {prefix}")
                if result.stderr:
                    print(f"  Error: {result.stderr[:100]}")
        except Exception as e:
            print(f"✗ ERROR with prefix {prefix}: {e}")

if __name__ == "__main__":
    print("Testing Polygon Flat Files Data Structure")
    print("=" * 50)
    
    # Test specific download first
    test_polygon_download()
    
    print("\n" + "=" * 50)
    print("Testing alternative prefixes if first failed")
    
    # Test alternative prefixes
    test_alternative_prefix()