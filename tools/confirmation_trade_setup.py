# tools/confirmation_trade_setup.py
import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional

class ConfirmationTradeSetup:
    def __init__(self):
        self.date_patterns = [
            r'(\d{1,2}/\d{1,2}/\d{2,4})',  # MM/DD/YY or MM/DD/YYYY
            r'(\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+\d{2,4})',  # DD MMM YYYY
            r'(\d{4}-\d{1,2}-\d{1,2})',  # YYYY-MM-DD
            r'(\d{1,2}/\d{1,2}/\d{2})',  # MM/DD/YY (2-digit year)
            r'(\d{1,2}\.\d{1,2}\.\d{2,4})',  # MM.DD.YYYY (European format)
        ]
        
        # Enhanced patterns for chart timestamps
        self.chart_patterns = [
            r'D:\s*(\d{1,2}/\d{1,2}/\d{2,4})\s+\d{1,2}:\d{2}\s*[AP]M',  # Chart date format
            r'(\d{1,2}/\d{1,2}/\d{2,4})\s+\d{1,2}:\d{2}:\d{2}',  # Date with time
            r'(\d{4}-\d{1,2}-\d{1,2})\s+\d{1,2}:\d{2}:\d{2}',  # ISO date with time
        ]
    
    def extract_dates_from_video_content(self, video_id: str, images: List[str], 
                                       manual_dates: Optional[List[str]] = None) -> Dict[str, Any]:
        """Extract dates from video screenshots and content with manual override capability"""
        dates_found = []
        options_data = []
        price_levels = {}
        chart_dates = []
        
        # Process each image for date extraction
        for image_desc in images:
            # Extract chart-specific dates
            for pattern in self.chart_patterns:
                matches = re.findall(pattern, image_desc, re.IGNORECASE)
                chart_dates.extend(matches)
            
            # Extract general dates using regex patterns
            for pattern in self.date_patterns:
                matches = re.findall(pattern, image_desc, re.IGNORECASE)
                dates_found.extend(matches)
            
            # Extract options expiration dates
            options_matches = re.findall(r'(\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+\d{2,4})', image_desc)
            options_data.extend(options_matches)
            
            # Extract price levels with context
            price_matches = re.findall(r'(\d+\.\d+)', image_desc)
            if price_matches:
                # Get context around the price (ticker symbol, etc.)
                context = self.extract_price_context(image_desc, price_matches)
                price_levels[context] = price_matches[:5]  # First 5 prices
        
        # Add manual dates if provided
        if manual_dates:
            dates_found.extend(manual_dates)
        
        # Remove duplicates while preserving order
        dates_found = list(dict.fromkeys(dates_found))
        options_data = list(dict.fromkeys(options_data))
        chart_dates = list(dict.fromkeys(chart_dates))
        
        return {
            "video_id": video_id,
            "extracted_dates": dates_found,
            "chart_dates": chart_dates,
            "options_expirations": options_data,
            "price_levels": price_levels,
            "manual_dates_added": manual_dates or [],
            "confidence_score": self.calculate_confidence(dates_found, options_data, chart_dates),
            "requires_manual_intervention": self.check_manual_intervention_needed(dates_found, options_data)
        }
    
    def extract_price_context(self, image_desc: str, prices: List[str]) -> str:
        """Extract context around price levels (ticker symbols, etc.)"""
        # Look for ticker symbols near prices
        ticker_pattern = r'\b[A-Z]{1,5}\b'
        tickers = re.findall(ticker_pattern, image_desc)
        
        if tickers:
            return f"{tickers[0]}_{prices[0] if prices else 'unknown'}"
        return f"unknown_{prices[0] if prices else 'unknown'}"
    
    def check_manual_intervention_needed(self, dates: List[str], options: List[str]) -> Dict[str, Any]:
        """Determine if manual intervention is needed for date extraction"""
        issues = []
        
        if not dates and not options:
            issues.append("No dates found in video content")
        
        if len(dates) == 0 and len(options) > 0:
            issues.append("Only options expiration dates found - may need chart dates")
        
        if len(dates) > 5:
            issues.append("Too many dates found - may need manual filtering")
        
        # Check for date format inconsistencies
        date_formats = set()
        for date in dates:
            if '/' in date:
                date_formats.add('slash')
            elif '-' in date:
                date_formats.add('dash')
            elif ' ' in date:
                date_formats.add('space')
        
        if len(date_formats) > 1:
            issues.append("Mixed date formats detected")
        
        return {
            "needs_intervention": len(issues) > 0,
            "issues": issues,
            "recommendations": self.generate_intervention_recommendations(issues)
        }
    
    def generate_intervention_recommendations(self, issues: List[str]) -> List[str]:
        """Generate specific recommendations for manual intervention"""
        recommendations = []
        
        for issue in issues:
            if "No dates found" in issue:
                recommendations.append("Manually extract dates from video timestamps or chart overlays")
            elif "Only options expiration dates" in issue:
                recommendations.append("Add chart analysis dates manually based on video timeline")
            elif "Too many dates" in issue:
                recommendations.append("Filter dates to focus on the specific trade demonstration period")
            elif "Mixed date formats" in issue:
                recommendations.append("Standardize date formats to YYYY-MM-DD for consistency")
        
        return recommendations
    
    def create_confirmation_strategy_spec(self, video_data: Dict[str, Any], strategy_name: str,
                                        manual_backtest_range: Optional[tuple] = None) -> Dict[str, Any]:
        """Create a strategy spec for confirmation testing with manual override capability"""
        
        # Use manual backtest range if provided, otherwise determine automatically
        if manual_backtest_range:
            start_date, end_date = manual_backtest_range
        else:
            start_date, end_date = self.determine_backtest_range(
                video_data["extracted_dates"], 
                video_data["chart_dates"]
            )
        
        # Extract tickers from the video content
        tickers = self.extract_tickers_from_content(video_data)
        
        spec = {
            "version": "1.0",
            "name": f"{strategy_name} Confirmation",
            "slug": f"{strategy_name.lower().replace(' ', '_')}_confirmation",
            "universe": tickers,
            "timeframe": "1min",
            "entry": {
                "signal_logic": [
                    "Extracted from video strategy",
                    "Confirmation based on video demonstration",
                    "Manual date intervention applied" if video_data.get("manual_dates_added") else "Automatic date extraction"
                ],
                "enter_time": "09:45:00"
            },
            "legs": [],
            "risk_exits": {},
            "sizing": {},
            "data": {
                "source": "polygon_flat",
                "paths": {
                    "equities_min": "data/processed/equities_min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet",
                    "equities_5min": "data/processed/equities_5min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet",
                    "options_min": "data/processed/options_min/{YYYY}/{MM}/{YYYY}-{MM}-{DD}.parquet"
                },
                "tz": "America/New_York"
            },
            "broker": {"name": "tradier", "account_type": "paper"},
            "backtest": {
                "start": start_date,
                "end": end_date,
                "cash": 100000,
                "fees": {"percent_fee": 0.001}
            },
            "outputs": [
                "settings.json", "tearsheet.csv", "tearsheet.html", 
                "trades.csv", "trades.html", "stats.csv"
            ],
            "confirmation_metadata": {
                "video_id": video_data["video_id"],
                "extracted_dates": video_data["extracted_dates"],
                "chart_dates": video_data.get("chart_dates", []),
                "options_expirations": video_data["options_expirations"],
                "price_levels": video_data["price_levels"],
                "manual_dates_added": video_data.get("manual_dates_added", []),
                "confidence_score": video_data["confidence_score"],
                "intervention_required": video_data.get("requires_manual_intervention", {}),
                "backtest_range_source": "manual" if manual_backtest_range else "automatic"
            }
        }
        
        return spec
    
    def determine_backtest_range(self, extracted_dates: List[str], chart_dates: List[str] = None) -> tuple[str, str]:
        """Determine appropriate backtest range based on extracted dates with enhanced logic"""
        all_dates = extracted_dates.copy()
        if chart_dates:
            all_dates.extend(chart_dates)
        
        if not all_dates:
            # Default to recent period if no dates found
            end_date = datetime.now() - timedelta(days=30)
            start_date = end_date - timedelta(days=90)
            return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
        
        # Convert dates to datetime objects with enhanced parsing
        parsed_dates = []
        for date_str in all_dates:
            try:
                parsed_date = self.parse_date_string(date_str)
                if parsed_date:
                    parsed_dates.append(parsed_date)
            except Exception as e:
                print(f"Warning: Could not parse date '{date_str}': {e}")
                continue
        
        if parsed_dates:
            # Use the earliest and latest dates found
            start_date = min(parsed_dates)
            end_date = max(parsed_dates)
            
            # Add buffer days for context (longer buffer for older dates)
            days_diff = (datetime.now() - start_date).days
            if days_diff > 365:  # Historical data
                buffer_days = 60
            else:  # Recent data
                buffer_days = 30
            
            start_date = start_date - timedelta(days=buffer_days)
            end_date = end_date + timedelta(days=buffer_days)
            
            return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
        
        # Fallback
        end_date = datetime.now() - timedelta(days=30)
        start_date = end_date - timedelta(days=90)
        return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
    
    def parse_date_string(self, date_str: str) -> Optional[datetime]:
        """Enhanced date parsing with multiple format support"""
        date_str = date_str.strip()
        
        # Handle various date formats
        formats_to_try = [
            "%Y-%m-%d",
            "%m/%d/%Y",
            "%m/%d/%y",
            "%d %b %Y",
            "%d %b %y",
            "%d %B %Y",
            "%d %B %y",
            "%m.%d.%Y",
            "%m.%d.%y"
        ]
        
        for fmt in formats_to_try:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        # Handle special cases
        if "FEB" in date_str.upper():
            # Convert "26 FEB 21" to "26 Feb 2021"
            date_str = date_str.replace("FEB", "Feb")
            if len(date_str.split()[-1]) == 2:
                date_str = date_str.replace(date_str.split()[-1], "20" + date_str.split()[-1])
            try:
                return datetime.strptime(date_str, "%d %b %Y")
            except ValueError:
                pass
        
        return None
    
    def extract_tickers_from_content(self, video_data: Dict[str, Any]) -> List[str]:
        """Extract ticker symbols from video content with enhanced detection"""
        # Based on your images, extract: TSLA, UBER, JD, etc.
        ticker_pattern = r'\b[A-Z]{1,5}\b'
        content_text = str(video_data)
        tickers = re.findall(ticker_pattern, content_text)
        
        # Enhanced common stock tickers list
        common_tickers = [
            'TSLA', 'UBER', 'JD', 'SPY', 'QQQ', 'IWM', 'DIA', 'AAPL', 'MSFT', 'GOOGL',
            'AMZN', 'NVDA', 'META', 'NFLX', 'AMD', 'INTC', 'CRM', 'ADBE', 'PYPL', 'NKE',
            'DIS', 'WMT', 'JPM', 'BAC', 'GS', 'JNJ', 'PFE', 'UNH', 'HD', 'PG'
        ]
        
        # Also extract from price levels context
        for context in video_data.get("price_levels", {}).keys():
            context_tickers = re.findall(ticker_pattern, context)
            tickers.extend(context_tickers)
        
        # Remove duplicates and filter
        unique_tickers = list(set(tickers))
        return [t for t in unique_tickers if t in common_tickers]
    
    def calculate_confidence(self, dates: List[str], options: List[str], chart_dates: List[str] = None) -> float:
        """Calculate confidence score for extracted data with enhanced scoring"""
        score = 0.0
        
        # Base scoring
        if dates:
            score += 0.3
        if options:
            score += 0.2
        if chart_dates:
            score += 0.2
        
        # Quantity bonuses
        if len(dates) > 1:
            score += 0.1
        if len(options) > 1:
            score += 0.05
        if chart_dates and len(chart_dates) > 0:
            score += 0.1
        
        # Consistency bonus
        if dates and options:
            score += 0.05
        
        return min(score, 1.0)

def main():
    parser = argparse.ArgumentParser(description="Setup confirmation trades from video content")
    parser.add_argument("--video-id", required=True, help="YouTube video ID")
    parser.add_argument("--strategy-name", required=True, help="Name of the strategy")
    parser.add_argument("--images", nargs="+", help="Image descriptions from video")
    parser.add_argument("--manual-dates", nargs="+", help="Manually specified dates (YYYY-MM-DD format)")
    parser.add_argument("--backtest-start", help="Manual backtest start date (YYYY-MM-DD)")
    parser.add_argument("--backtest-end", help="Manual backtest end date (YYYY-MM-DD)")
    parser.add_argument("--output-dir", default="strategies", help="Output directory")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode for manual intervention")
    
    args = parser.parse_args()
    
    setup = ConfirmationTradeSetup()
    
    # Extract data from video content
    video_data = setup.extract_dates_from_video_content(
        args.video_id, 
        args.images or [], 
        args.manual_dates
    )
    
    # Check if manual intervention is needed
    if video_data["requires_manual_intervention"]["needs_intervention"]:
        print("\n⚠️  Manual intervention may be needed:")
        for issue in video_data["requires_manual_intervention"]["issues"]:
            print(f"  - {issue}")
        
        for rec in video_data["requires_manual_intervention"]["recommendations"]:
            print(f"  💡 {rec}")
        
        if args.interactive:
            print("\n🔧 Interactive mode:")
            manual_dates = input("Enter additional dates (comma-separated, YYYY-MM-DD format): ").strip()
            if manual_dates:
                additional_dates = [d.strip() for d in manual_dates.split(",")]
                video_data = setup.extract_dates_from_video_content(
                    args.video_id, 
                    args.images or [], 
                    video_data.get("manual_dates_added", []) + additional_dates
                )
    
    # Determine backtest range
    manual_range = None
    if args.backtest_start and args.backtest_end:
        manual_range = (args.backtest_start, args.backtest_end)
    
    # Create strategy spec
    spec = setup.create_confirmation_strategy_spec(video_data, args.strategy_name, manual_range)
    
    # Save to file
    output_path = Path(args.output_dir) / f"{spec['slug']}" / "strategy_spec.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(spec, f, indent=2)
    
    print(f"\n✅ Confirmation strategy spec created: {output_path}")
    print(f"📊 Confidence score: {video_data['confidence_score']:.2f}")
    print(f"📅 Extracted dates: {video_data['extracted_dates']}")
    print(f"📈 Chart dates: {video_data.get('chart_dates', [])}")
    print(f"⏰ Options expirations: {video_data['options_expirations']}")
    print(f"💰 Price levels: {list(video_data['price_levels'].keys())}")
    print(f"🎯 Backtest range: {spec['backtest']['start']} to {spec['backtest']['end']}")
    print(f"📋 Tickers: {spec['universe']}")

if __name__ == "__main__":
    main()
