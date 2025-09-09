#!/usr/bin/env python3
"""
Inline Report Viewer
Display strategy run results with rich formatting, scrolling, and export options
"""

import json
import sys
from pathlib import Path
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.tree import Tree
from rich.prompt import Prompt
from rich.layout import Layout
from rich.live import Live
from rich.text import Text
from rich import box
import argparse
from typing import Dict, Any, Optional

console = Console()

class ReportViewer:
    def __init__(self, run_path: Path):
        self.run_path = run_path
        self.slug = run_path.parent.parent.name
        self.run_id = run_path.name
        
    def load_data(self) -> Dict[str, Any]:
        """Load all report data from run directory"""
        data = {}
        
        # Load JSON files
        for json_file in ['evaluation.json', 'settings.json']:
            file_path = self.run_path / json_file
            if file_path.exists():
                try:
                    with open(file_path, 'r') as f:
                        data[json_file.replace('.json', '')] = json.load(f)
                except Exception as e:
                    data[json_file.replace('.json', '')] = f"Error loading: {e}"
        
        # Load CSV files
        for csv_file in ['trades.csv', 'tearsheet.csv', 'stats.csv']:
            file_path = self.run_path / csv_file
            if file_path.exists():
                try:
                    df = pd.read_csv(file_path)
                    data[csv_file.replace('.csv', '')] = df
                except Exception as e:
                    data[csv_file.replace('.csv', '')] = f"Error loading: {e}"
        
        return data
    
    def create_header(self) -> Panel:
        """Create header panel with run info"""
        header_text = f"""[bold blue]{self.slug.upper()}[/bold blue]
Run ID: [green]{self.run_id}[/green]
Path: [dim]{self.run_path}[/dim]"""
        return Panel(header_text, title="📊 Strategy Run Report", border_style="blue")
    
    def create_evaluation_panel(self, evaluation: Dict) -> Panel:
        """Create evaluation results panel"""
        if isinstance(evaluation, str):
            return Panel(f"[red]{evaluation}[/red]", title="❌ Evaluation Error")
        
        passed = evaluation.get('passed', False)
        status_color = "green" if passed else "red"
        status_icon = "✅" if passed else "❌"
        
        table = Table(show_header=True, header_style="bold magenta", box=box.ROUNDED)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        table.add_column("Threshold", justify="right")
        table.add_column("Result")
        
        checks = evaluation.get('checks', {})
        for metric, data in checks.items():
            value = data.get('value', 'N/A')
            threshold = data.get('threshold', 'N/A')
            op = data.get('op', '')
            check_passed = data.get('passed', False)
            result_icon = "✅" if check_passed else "❌"
            
            # Format values
            if isinstance(value, float):
                if metric in ['sharpe', 'win_rate']:
                    value_str = f"{value:.3f}"
                elif metric == 'max_drawdown':
                    value_str = f"{value:.1%}"
                else:
                    value_str = f"{value:.2f}"
            else:
                value_str = str(value)
            
            if isinstance(threshold, float):
                if metric in ['sharpe', 'win_rate']:
                    threshold_str = f"{op} {threshold:.3f}"
                elif metric == 'max_drawdown':
                    threshold_str = f"{op} {threshold:.1%}"
                else:
                    threshold_str = f"{op} {threshold:.2f}"
            else:
                threshold_str = f"{op} {threshold}"
            
            table.add_row(
                metric.replace('_', ' ').title(),
                value_str,
                threshold_str,
                result_icon
            )
        
        return Panel(table, title=f"{status_icon} Strategy Evaluation - [bold {status_color}]{'PASSED' if passed else 'FAILED'}[/bold {status_color}]")
    
    def create_trades_panel(self, trades_df) -> Panel:
        """Create trades summary panel"""
        if isinstance(trades_df, str):
            return Panel(f"[red]{trades_df}[/red]", title="❌ Trades Error")
        
        if trades_df.empty:
            return Panel("[yellow]No trades found[/yellow]", title="📈 Trades Summary")
        
        # Clean up the data
        if 'pnl' in trades_df.columns:
            trades_df['pnl'] = pd.to_numeric(trades_df['pnl'], errors='coerce')
        
        table = Table(show_header=True, header_style="bold green", box=box.ROUNDED)
        
        # Add columns dynamically based on available data
        columns = ['date', 'symbol', 'side', 'price', 'pnl']
        display_columns = [col for col in columns if col in trades_df.columns]
        
        for col in display_columns:
            table.add_column(col.upper(), justify="right" if col in ['price', 'pnl'] else "left")
        
        # Show first 10 trades
        for _, row in trades_df.head(10).iterrows():
            row_data = []
            for col in display_columns:
                value = row[col]
                if col == 'pnl' and pd.notna(value):
                    color = "green" if value > 0 else "red" if value < 0 else "white"
                    row_data.append(f"[{color}]{value:.2f}[/{color}]")
                elif col == 'price' and pd.notna(value):
                    row_data.append(f"{value:.2f}")
                else:
                    row_data.append(str(value))
            table.add_row(*row_data)
        
        if len(trades_df) > 10:
            table.add_row(*["..." for _ in display_columns])
        
        summary = f"Total Trades: {len(trades_df)}"
        if 'pnl' in trades_df.columns and not trades_df['pnl'].isna().all():
            total_pnl = trades_df['pnl'].sum()
            avg_pnl = trades_df['pnl'].mean()
            summary += f" | Total P&L: {total_pnl:.2f} | Avg P&L: {avg_pnl:.2f}"
        
        return Panel(table, title=f"📈 Trades Summary ({summary})")
    
    def create_stats_panel(self, stats_df) -> Panel:
        """Create statistics panel"""
        if isinstance(stats_df, str):
            return Panel(f"[red]{stats_df}[/red]", title="❌ Stats Error")
        
        if stats_df.empty:
            return Panel("[yellow]No statistics available[/yellow]", title="📊 Performance Stats")
        
        table = Table(show_header=True, header_style="bold cyan", box=box.ROUNDED)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        
        for _, row in stats_df.iterrows():
            if len(row) >= 2:
                metric = str(row.iloc[0])
                value = str(row.iloc[1])
                table.add_row(metric, value)
        
        return Panel(table, title="📊 Performance Statistics")
    
    def display_full_report(self, data: Dict[str, Any]):
        """Display complete report"""
        console.clear()
        
        # Header
        console.print(self.create_header())
        console.print()
        
        # Evaluation
        if 'evaluation' in data:
            console.print(self.create_evaluation_panel(data['evaluation']))
            console.print()
        
        # Trades
        if 'trades' in data:
            console.print(self.create_trades_panel(data['trades']))
            console.print()
        
        # Stats
        if 'stats' in data:
            console.print(self.create_stats_panel(data['stats']))
            console.print()
        
        # Settings
        if 'settings' in data and not isinstance(data['settings'], str):
            settings_text = json.dumps(data['settings'], indent=2)
            console.print(Panel(f"[dim]{settings_text}[/dim]", title="⚙️ Run Settings"))
    
    def export_data(self, data: Dict[str, Any], format: str = 'json'):
        """Export data to different formats"""
        export_dir = Path("exports")
        export_dir.mkdir(exist_ok=True)
        
        filename = f"{self.slug}_{self.run_id}_report"
        
        if format == 'json':
            # Convert DataFrames to dict for JSON serialization
            export_data = {}
            for key, value in data.items():
                if isinstance(value, pd.DataFrame):
                    export_data[key] = value.to_dict('records')
                else:
                    export_data[key] = value
            
            filepath = export_dir / f"{filename}.json"
            with open(filepath, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
        
        elif format == 'csv':
            # Export each DataFrame as separate CSV
            for key, value in data.items():
                if isinstance(value, pd.DataFrame):
                    filepath = export_dir / f"{filename}_{key}.csv"
                    value.to_csv(filepath, index=False)
        
        elif format == 'html':
            # Create HTML report
            html_content = self.create_html_report(data)
            filepath = export_dir / f"{filename}.html"
            with open(filepath, 'w') as f:
                f.write(html_content)
        
        console.print(f"[green]✅ Exported to: {filepath}[/green]")
        return filepath
    
    def create_html_report(self, data: Dict[str, Any]) -> str:
        """Create HTML report"""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{self.slug} - {self.run_id} Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .passed {{ color: green; }}
                .failed {{ color: red; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{self.slug.upper()} Strategy Report</h1>
                <p><strong>Run ID:</strong> {self.run_id}</p>
                <p><strong>Path:</strong> {self.run_path}</p>
            </div>
        """
        
        # Add evaluation section
        if 'evaluation' in data and not isinstance(data['evaluation'], str):
            evaluation = data['evaluation']
            passed = evaluation.get('passed', False)
            status_class = 'passed' if passed else 'failed'
            
            html += f"""
            <div class="section">
                <h2 class="{status_class}">Evaluation: {'PASSED' if passed else 'FAILED'}</h2>
                <table>
                    <tr><th>Metric</th><th>Value</th><th>Threshold</th><th>Result</th></tr>
            """
            
            checks = evaluation.get('checks', {})
            for metric, check_data in checks.items():
                value = check_data.get('value', 'N/A')
                threshold = check_data.get('threshold', 'N/A')
                op = check_data.get('op', '')
                check_passed = check_data.get('passed', False)
                result = '✅' if check_passed else '❌'
                
                html += f"""
                    <tr>
                        <td>{metric.replace('_', ' ').title()}</td>
                        <td>{value}</td>
                        <td>{op} {threshold}</td>
                        <td>{result}</td>
                    </tr>
                """
            
            html += "</table></div>"
        
        # Add trades section
        if 'trades' in data and isinstance(data['trades'], pd.DataFrame):
            html += f"""
            <div class="section">
                <h2>Trades</h2>
                {data['trades'].to_html(classes='trades-table', escape=False)}
            </div>
            """
        
        html += "</body></html>"
        return html

def find_latest_run(slug: str) -> Optional[Path]:
    """Find the latest run for a strategy"""
    strategy_dir = Path("strategies") / slug / "results"
    if not strategy_dir.exists():
        return None
    
    run_dirs = [d for d in strategy_dir.iterdir() if d.is_dir()]
    if not run_dirs:
        return None
    
    # Sort by directory name (which includes timestamp)
    latest_run = sorted(run_dirs, key=lambda x: x.name)[-1]
    return latest_run

def list_available_runs() -> Dict[str, list]:
    """List all available runs grouped by strategy"""
    strategies = {}
    strategies_dir = Path("strategies")
    
    for strategy_dir in strategies_dir.iterdir():
        if strategy_dir.is_dir():
            results_dir = strategy_dir / "results"
            if results_dir.exists():
                runs = [d.name for d in results_dir.iterdir() if d.is_dir()]
                if runs:
                    strategies[strategy_dir.name] = sorted(runs, reverse=True)  # Latest first
    
    return strategies

def main():
    parser = argparse.ArgumentParser(description="View strategy run reports inline")
    parser.add_argument("--slug", help="Strategy slug")
    parser.add_argument("--run-id", help="Specific run ID")
    parser.add_argument("--latest", action="store_true", help="Show latest run for strategy")
    parser.add_argument("--list", action="store_true", help="List all available runs")
    parser.add_argument("--export", choices=['json', 'csv', 'html'], help="Export report")
    
    args = parser.parse_args()
    
    if args.list:
        strategies = list_available_runs()
        
        tree = Tree("📊 Available Strategy Runs")
        for slug, runs in strategies.items():
            strategy_node = tree.add(f"[bold blue]{slug}[/bold blue]")
            for run_id in runs[:5]:  # Show latest 5 runs
                strategy_node.add(f"[green]{run_id}[/green]")
            if len(runs) > 5:
                strategy_node.add(f"[dim]... and {len(runs) - 5} more[/dim]")
        
        console.print(tree)
        return
    
    if not args.slug:
        console.print("[red]❌ Please specify --slug or use --list to see available runs[/red]")
        return
    
    if args.run_id:
        run_path = Path("strategies") / args.slug / "results" / args.run_id
    elif args.latest:
        run_path = find_latest_run(args.slug)
        if not run_path:
            console.print(f"[red]❌ No runs found for strategy: {args.slug}[/red]")
            return
    else:
        console.print(f"[red]❌ Please specify --run-id or use --latest[/red]")
        return
    
    if not run_path.exists():
        console.print(f"[red]❌ Run not found: {run_path}[/red]")
        return
    
    # Create and display report
    viewer = ReportViewer(run_path)
    data = viewer.load_data()
    
    viewer.display_full_report(data)
    
    # Interactive menu
    while True:
        console.print("\n[bold cyan]Options:[/bold cyan]")
        console.print("1. 🔄 Refresh")
        console.print("2. 💾 Export JSON")
        console.print("3. 📊 Export CSV")
        console.print("4. 🌐 Export HTML")
        console.print("5. 📁 Open in file explorer")
        console.print("6. ❌ Exit")
        
        choice = Prompt.ask("Choose an option", choices=["1", "2", "3", "4", "5", "6"], default="6")
        
        if choice == "1":
            data = viewer.load_data()
            viewer.display_full_report(data)
        elif choice == "2":
            viewer.export_data(data, 'json')
        elif choice == "3":
            viewer.export_data(data, 'csv')
        elif choice == "4":
            viewer.export_data(data, 'html')
        elif choice == "5":
            import subprocess
            subprocess.run(f'explorer "{run_path}"', shell=True)
        elif choice == "6":
            break

if __name__ == "__main__":
    main()
