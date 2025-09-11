#!/usr/bin/env python3
"""
Strategy Generator - Bridge between ai15 assistant approach and RBI workflow
Processes PDF/YouTube/text inputs to generate trading strategies and specs
"""

import argparse
import json
import os
import re
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import PyPDF2
import requests
from io import BytesIO
from openai import OpenAI
from youtube_transcript_api import YouTubeTranscriptApi

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv not available, try manual .env loading
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))


class StrategyGenerator:
    def __init__(self):
        # Try to get API keys for different providers
        self.openai_key = os.environ.get('OPENAI_API_KEY')
        self.google_key = os.environ.get('GOOGLE_API_KEY')
        
        # Initialize clients based on available keys
        self.openai_client = None
        self.google_client = None
        
        if self.openai_key:
            self.openai_client = OpenAI(api_key=self.openai_key)
        
        if self.google_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.google_key)
                self.google_client = genai.GenerativeModel('gemini-1.5-flash')
            except ImportError:
                print("Warning: google-generativeai not installed. Install with: pip install google-generativeai")
        
        if not self.openai_client and not self.google_client:
            raise ValueError("Either OPENAI_API_KEY or GOOGLE_API_KEY environment variable required")
        
    def chat_completion(self, content: str, system_prompt: str) -> Optional[str]:
        """Modern chat completion using available provider"""
        
        # Prefer Gemini if available (since it's configured as main model)
        if self.google_client:
            try:
                prompt = f"{system_prompt}\n\nUser: {content}"
                response = self.google_client.generate_content(prompt)
                return response.text
            except Exception as e:
                print(f"Gemini API error: {e}")
                if not self.openai_client:
                    return None
        
        # Fallback to OpenAI
        if self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content}
                    ],
                    temperature=0.7,
                    max_tokens=4000
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"OpenAI API error: {e}")
                return None
        
        return None



    def get_youtube_transcript(self, video_id: str) -> Optional[str]:
        try:
            # Create an instance and use the correct API method
            api = YouTubeTranscriptApi()
            transcript_data = api.fetch(video_id, languages=['en'])
            return ' '.join([entry.text for entry in transcript_data])
        except Exception as e:
            print(f"Error fetching transcript: {e}")
            return None

    def get_pdf_text(self, url_or_path: str) -> Optional[str]:
        try:
            if url_or_path.startswith("http"):
                response = requests.get(url_or_path)
                pdf_content = BytesIO(response.content)
                pdf = PyPDF2.PdfReader(pdf_content)
            else:
                # Read the entire file into memory first
                with open(url_or_path, "rb") as file:
                    pdf_content = BytesIO(file.read())
                pdf = PyPDF2.PdfReader(pdf_content)
                    
            text = ""
            for page in pdf.pages:
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                except Exception as page_error:
                    print(f"Warning: Could not extract text from page: {page_error}")
                    continue
            
            return text if text.strip() else None
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return None

    def chunk_text(self, text: str, chunk_size: int = 2500) -> List[str]:
        """Break large text into manageable chunks and summarize"""
        chunks = textwrap.wrap(text, chunk_size)
        summaries = []
        
        for i, chunk in enumerate(chunks, start=1):
            prompt = f"Summarize the key trading concepts and strategies from this text chunk:\n\n{chunk}"
            summary = self.chat_completion(prompt, "You are a trading strategy analyst.")
            print(f'{i} out of {len(chunks)} chunks processed')
            summaries.append(summary)
            
        return summaries

    def generate_strategy_description(self, input_content: str) -> Optional[str]:
        """Create strategy description using modern chat completion"""
        print("Generating strategy using modern AI completion...")
        
        # Process large content by chunking if needed
        if len(input_content) > 10000:
            chunks = self.chunk_text(input_content)
            input_content = "\n\n".join(chunks)
        
        system_prompt = """You are an expert trading strategy developer. Create detailed, implementable trading strategies based on any input content provided. Focus on clear entry/exit rules, risk management, and practical implementation details."""
        
        user_content = f"""Based on this input, create a comprehensive trading strategy:

{input_content}

The strategy should include:
1. Clear entry and exit conditions
2. Risk management rules (stop losses, position sizing)
3. Position sizing approach
4. Market conditions where it works best
5. Key parameters and timeframes
6. Expected performance characteristics
7. Implementation considerations

Output only the strategy description - no code. Be specific and actionable."""
        
        return self.chat_completion(user_content, system_prompt)

    def create_strategy_spec(self, strategy_description: str, slug: str) -> Dict[str, Any]:
        """Convert strategy description to RBI-compatible spec"""
        # Extract key information using AI
        analysis_prompt = f"""Analyze this trading strategy and extract key parameters:

{strategy_description}

Respond with a JSON object containing:
- timeframe (e.g., "1d", "1h", "5m")
- indicators (list of technical indicators used)
- entry_conditions (brief description)
- exit_conditions (brief description)
- risk_per_trade (as decimal, e.g., 0.02 for 2%)
- max_positions (integer)
- description (one-line summary)

Only respond with valid JSON."""

        try:
            analysis = self.chat_completion(analysis_prompt, "You are a trading system analyst. Return only valid JSON.")
            params = json.loads(analysis)
        except:
            # Fallback defaults
            params = {
                "timeframe": "1d",
                "indicators": ["sma", "rsi"],
                "entry_conditions": "Based on extracted strategy",
                "exit_conditions": "Stop loss and take profit",
                "risk_per_trade": 0.02,
                "max_positions": 3,
                "description": "AI-generated strategy"
            }

        # Create RBI-compatible spec
        spec = {
            "name": slug.replace("_", " ").title(),
            "slug": slug,
            "description": params.get("description", strategy_description[:100] + "..."),
            "strategy_description": strategy_description,
            "parameters": {
                "timeframe": params.get("timeframe", "1d"),
                "risk_per_trade": params.get("risk_per_trade", 0.02),
                "max_positions": params.get("max_positions", 3),
                "indicators": params.get("indicators", ["sma", "rsi"])
            },
            "entry_conditions": params.get("entry_conditions", "AI-defined conditions"),
            "exit_conditions": params.get("exit_conditions", "AI-defined exits"),
            "backtest": {
                "start": "2023-01-01",
                "end": "2023-12-31",
                "initial_cash": 100000,
                "commission": 0.001
            },
            "generated_from": "AI Strategy Generator",
            "generated_at": datetime.now().isoformat()
        }
        
        return spec

    def process_input(self, input_source: str, slug: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Process various input types and generate strategy + spec"""
        
        # Detect input type and extract content
        content = None
        
        # YouTube video
        youtube_pattern = r"(https?:\/\/)?(www\.)?(youtube\.com|youtu\.be)\/(watch\?v=)?([a-zA-Z0-9\-_]+)"
        youtube_match = re.match(youtube_pattern, input_source)
        
        if youtube_match:
            video_id = youtube_match.groups()[-1]
            print(f"Extracting YouTube transcript for video: {video_id}")
            content = self.get_youtube_transcript(video_id)
            
        # PDF file
        elif input_source.lower().endswith('.pdf'):
            print(f"Extracting PDF content: {input_source}")
            content = self.get_pdf_text(input_source)
            
        # Text file
        elif os.path.isfile(input_source):
            print(f"Reading text file: {input_source}")
            with open(input_source, 'r', encoding='utf-8') as f:
                content = f.read()
                
        # Direct text input
        else:
            print("Processing direct text input")
            content = input_source

        if not content:
            print("Failed to extract content from input")
            return None

        print("Generating strategy description...")
        strategy_description = self.generate_strategy_description(content)
        
        if not strategy_description:
            print("Failed to generate strategy description")
            return None

        print("Creating strategy specification...")
        spec = self.create_strategy_spec(strategy_description, slug)
        
        return strategy_description, spec


def main():
    parser = argparse.ArgumentParser(description="Generate trading strategies from various inputs")
    parser.add_argument("input", help="Input source: text, file path, PDF URL/path, or YouTube URL")
    parser.add_argument("--slug", required=True, help="Strategy slug/name")
    parser.add_argument("--output-dir", default="strategies", help="Output directory for strategy")
    
    args = parser.parse_args()
    
    generator = StrategyGenerator()
    result = generator.process_input(args.input, args.slug)
    
    if not result:
        print("Failed to generate strategy")
        return 1
        
    strategy_description, spec = result
    
    # Create output directory
    output_dir = Path(args.output_dir) / args.slug
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save strategy description
    strategy_file = output_dir / "strategy_description.txt"
    with open(strategy_file, 'w', encoding='utf-8') as f:
        f.write(strategy_description)
    
    # Save spec
    spec_file = output_dir / "strategy_spec.json"
    with open(spec_file, 'w', encoding='utf-8') as f:
        json.dump(spec, f, indent=2)
    
    print(f"\nStrategy generated successfully!")
    print(f"Description: {strategy_file}")
    print(f"Spec: {spec_file}")
    print(f"\nNext steps:")
    print(f"python tools/rbi.py --slug {args.slug} --demo --symbol SPY")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
