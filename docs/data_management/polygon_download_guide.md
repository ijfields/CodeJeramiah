# Polygon Data Download & Processing Guide

## **🎯 Quick Start: Download May 2023 Data**

### **Step 1: Check Credentials**
```bash
# Verify Polygon S3 credentials are set
python -c "from credentials import get_polygon_s3_key; print('S3 Key:', get_polygon_s3_key()[:10] + '...')"
```

### **Step 2: Check Available Data**
```bash
# List available options data
python scripts/list_polygon_prefix.py --prefix us_options_opra/minute_aggs_v1/

# List available stocks data  
python scripts/list_polygon_prefix.py --prefix us_stocks_sip/minute_aggs_v1/
```

### **Step 3: Download Options Data**
```bash
# Download May 2023 options data
python tools/download_polygon_flatfiles.py \
  --mode boto3 \
  --prefix us_options_opra/minute_aggs_v1/ \
  --contains 2023/05 \
  --dest data/raw/polygon_flatfiles
```

### **Step 4: Download Stocks Data**
```bash
# Download May 2023 stocks data
python tools/download_polygon_flatfiles.py \
  --mode boto3 \
  --prefix us_stocks_sip/minute_aggs_v1/ \
  --contains 2023/05 \
  --dest data/raw/polygon_flatfiles
```

### **Step 5: Process to Parquet**
```bash
# Process options data
python scripts/process_options_minute_aggs.py \
  --start-date 2023-05-01 \
  --end-date 2023-05-31 \
  --in-root data/polygon/options_minute \
  --out-root data/processed/options_min

# Process stocks data
python scripts/process_stock_minute_aggs.py \
  --start-date 2023-05-01 \
  --end-date 2023-05-31 \
  --in-root data/polygon/stocks_minute \
  --out-root data/processed/equities_min
```

### **Step 6: Verify Data**
```bash
# Check processed files exist
ls -la data/processed/options_min/2023/05/
ls -la data/processed/equities_min/2023/05/
```

## **🔧 Troubleshooting**

### **Issue: No files downloaded**
**Possible Causes:**
1. **Missing credentials** - Check `.env` file has `POLY_S3_KEY` and `POLY_S3_SECRET`
2. **Wrong prefix** - Verify prefix exists using `list_polygon_prefix.py`
3. **No data for date range** - Try different dates or check availability

**Solutions:**
```bash
# Check credentials
python -c "from credentials import get_polygon_s3_key, get_polygon_s3_secret; print('S3 Key:', bool(get_polygon_s3_key())); print('S3 Secret:', bool(get_polygon_s3_secret()))"

# Check available data
python scripts/list_polygon_prefix.py --prefix us_options_opra/minute_aggs_v1/ | grep 2023
```

### **Issue: Processing fails**
**Possible Causes:**
1. **Missing raw data** - Check `data/polygon/` directories
2. **Wrong date format** - Use YYYY-MM-DD format
3. **Permission issues** - Check write permissions on output directories

**Solutions:**
```bash
# Check raw data exists
ls -la data/polygon/options_minute/2023/05/
ls -la data/polygon/stocks_minute/2023/05/

# Check output directory permissions
ls -la data/processed/
```

## **📊 Data Validation**

### **Check Downloaded Files**
```bash
# Count files downloaded
find data/raw/polygon_flatfiles/2023/05/ -name "*.csv" | wc -l

# Check file sizes (should be > 0)
ls -la data/raw/polygon_flatfiles/2023/05/ | grep -v "^total"
```

### **Check Processed Files**
```bash
# Count parquet files
find data/processed/options_min/2023/05/ -name "*.parquet" | wc -l
find data/processed/equities_min/2023/05/ -name "*.parquet" | wc -l

# Check file sizes
ls -la data/processed/options_min/2023/05/*.parquet
ls -la data/processed/equities_min/2023/05/*.parquet
```

## **🚀 Alternative: Use Existing Data**

If Polygon S3 access is not available, use existing data:

### **Check Available Data**
```bash
# List existing processed data
find data/processed/ -name "*.parquet" | head -20

# Find available date ranges
ls data/processed/options_min/
ls data/processed/equities_min/
```

### **Use Available Data for Testing**
```bash
# Test with January 2023 (if available)
python scripts/run_month_backtest.py --strategy zrce_gemini --start-date 2023-01-01 --end-date 2023-01-31
```

## **📈 Performance Tips**

### **Download Optimization**
- **Use specific dates** instead of broad ranges
- **Download during off-peak hours** to avoid rate limits
- **Check file sizes** to ensure complete downloads

### **Processing Optimization**
- **Process in chunks** for large date ranges
- **Monitor memory usage** during processing
- **Validate output files** before proceeding

## **🔍 Data Quality Checks**

### **Expected File Structure**
```
data/processed/
├── options_min/
│   └── 2023/
│       └── 05/
│           ├── 2023-05-01.parquet
│           ├── 2023-05-02.parquet
│           └── ...
└── equities_min/
    └── 2023/
        └── 05/
            ├── 2023-05-01.parquet
            ├── 2023-05-02.parquet
            └── ...
```

### **File Size Expectations**
- **Options data**: ~50-200MB per day
- **Stocks data**: ~10-50MB per day
- **Parquet files**: ~20-80% of original CSV size

## **📝 Logging & Monitoring**

### **Enable Verbose Logging**
```bash
# Set log level for debugging
export TASKMASTER_LOG_LEVEL=DEBUG

# Run with verbose output
python tools/download_polygon_flatfiles.py --verbose --mode boto3 ...
```

### **Monitor Progress**
```bash
# Watch file creation
watch -n 5 'ls -la data/raw/polygon_flatfiles/2023/05/ | wc -l'

# Monitor disk space
df -h data/
```

## **🔄 Complete Workflow Example**

```bash
#!/bin/bash
# Complete workflow for May 2023 data

echo "🔍 Checking credentials..."
python -c "from credentials import get_polygon_s3_key; print('S3 Key available:', bool(get_polygon_s3_key()))"

echo "📋 Checking available data..."
python scripts/list_polygon_prefix.py --prefix us_options_opra/minute_aggs_v1/ | grep 2023

echo "⬇️ Downloading options data..."
python tools/download_polygon_flatfiles.py \
  --mode boto3 \
  --prefix us_options_opra/minute_aggs_v1/ \
  --contains 2023/05 \
  --dest data/raw/polygon_flatfiles

echo "⬇️ Downloading stocks data..."
python tools/download_polygon_flatfiles.py \
  --mode boto3 \
  --prefix us_stocks_sip/minute_aggs_v1/ \
  --contains 2023/05 \
  --dest data/raw/polygon_flatfiles

echo "⚙️ Processing options data..."
python scripts/process_options_minute_aggs.py \
  --start-date 2023-05-01 \
  --end-date 2023-05-31 \
  --in-root data/polygon/options_minute \
  --out-root data/processed/options_min

echo "⚙️ Processing stocks data..."
python scripts/process_stock_minute_aggs.py \
  --start-date 2023-05-01 \
  --end-date 2023-05-31 \
  --in-root data/polygon/stocks_minute \
  --out-root data/processed/equities_min

echo "✅ Verification..."
ls -la data/processed/options_min/2023/05/ | head -5
ls -la data/processed/equities_min/2023/05/ | head -5

echo "🎯 Ready for backtesting!"
```









