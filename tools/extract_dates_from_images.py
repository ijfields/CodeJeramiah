#!/usr/bin/env python3
"""
Extract dates from Think or Swim chart images using OCR
"""

import os
import re
from datetime import datetime
import pytesseract
from PIL import Image
import pandas as pd

def extract_date_from_image(image_path):
    """Extract date from Think or Swim chart image using OCR"""
    try:
        # Open the image
        image = Image.open(image_path)
        
        # Crop the upper left area where the date typically appears
        # Think or Swim usually shows date in upper left
        width, height = image.size
        crop_box = (0, 0, width // 3, height // 6)  # Upper left quarter
        cropped_image = image.crop(crop_box)
        
        # Use OCR to extract text
        text = pytesseract.image_to_string(cropped_image)
        
        # Look for date patterns
        date_patterns = [
            r'(\d{1,2}/\d{1,2}/\d{2,4})',  # MM/DD/YYYY or M/D/YY
            r'(\d{1,2}-\d{1,2}-\d{2,4})',  # MM-DD-YYYY
            r'(\w+ \d{1,2},? \d{4})',      # Month DD, YYYY
            r'(\d{1,2} \w+ \d{4})',        # DD Month YYYY
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text)
            if match:
                date_str = match.group(1)
                print(f"Found date in {os.path.basename(image_path)}: {date_str}")
                return date_str
        
        print(f"No date found in {os.path.basename(image_path)}")
        print(f"OCR text: {text[:200]}...")  # Show first 200 chars
        return None
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def process_all_images():
    """Process all chart images and extract dates"""
    images_dir = "public/match/images"
    
    if not os.path.exists(images_dir):
        print(f"Directory {images_dir} not found!")
        return
    
    results = []
    
    # Get all PNG files
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.png')]
    image_files.sort()  # Sort for consistent order
    
    print(f"Processing {len(image_files)} images...")
    print("=" * 50)
    
    for image_file in image_files:
        image_path = os.path.join(images_dir, image_file)
        date = extract_date_from_image(image_path)
        
        results.append({
            'filename': image_file,
            'date': date,
            'chart_number': image_file.replace('.png', '')
        })
    
    # Create results DataFrame
    df = pd.DataFrame(results)
    
    # Save results
    df.to_csv('chart_dates.csv', index=False)
    
    print("\n" + "=" * 50)
    print("SUMMARY:")
    print(f"Total images processed: {len(results)}")
    print(f"Dates found: {len([r for r in results if r['date']])}")
    print(f"Dates not found: {len([r for r in results if not r['date']])}")
    
    # Show results with dates
    print("\nIMAGES WITH DATES:")
    for result in results:
        if result['date']:
            print(f"{result['filename']}: {result['date']}")
    
    print("\nIMAGES WITHOUT DATES:")
    for result in results:
        if not result['date']:
            print(f"{result['filename']}: No date found")
    
    return df

if __name__ == "__main__":
    # Check if tesseract is installed
    try:
        pytesseract.get_tesseract_version()
        print("Tesseract found, processing images...")
        results_df = process_all_images()
    except Exception as e:
        print(f"Tesseract not found or not working: {e}")
        print("Please install tesseract-ocr:")
        print("Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
        print("Mac: brew install tesseract")
        print("Linux: sudo apt-get install tesseract-ocr") 