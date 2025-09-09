from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

import streamlit as st
import sqlite3
import plotly.express as px
import plotly.graph_objects as go


def load_run_data(run_dir):
    """Load all data from a run directory"""
    data = {}
    
    # Load JSON files
    for json_file in ['evaluation.json', 'settings.json']:
        file_path = run_dir / json_file
        if file_path.exists():
            try:
                with open(file_path, 'r') as f:
                    data[json_file.replace('.json', '')] = json.load(f)
            except Exception as e:
                data[json_file.replace('.json', '')] = f"Error loading: {e}"
    
    # Load CSV files
    for csv_file in ['trades.csv', 'tearsheet.csv', 'stats.csv']:
        file_path = run_dir / csv_file
        if file_path.exists():
            try:
                df = pd.read_csv(file_path)
                data[csv_file.replace('.csv', '')] = df
            except Exception as e:
                data[csv_file.replace('.csv', '')] = f"Error loading: {e}"
    
    return data


def create_evaluation_display(evaluation):
    """Create enhanced evaluation display"""
    if isinstance(evaluation, str):
        st.error(f"Evaluation Error: {evaluation}")
        return
    
    passed = evaluation.get('passed', False)
    status_color = "green" if passed else "red"
    
    # Status header
    st.markdown(f"### 📊 Evaluation Results")
    st.markdown(f"**Status:** :{status_color}[{'✅ PASSED' if passed else '❌ FAILED'}]")
    
    # Metrics table
    checks = evaluation.get('checks', {})
    if checks:
        metrics_data = []
        for metric, data in checks.items():
            value = data.get('value', 'N/A')
            threshold = data.get('threshold', 'N/A')
            op = data.get('op', '')
            check_passed = data.get('passed', False)
            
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
            
            metrics_data.append({
                'Metric': metric.replace('_', ' ').title(),
                'Value': value_str,
                'Threshold': f"{op} {threshold}",
                'Result': "✅" if check_passed else "❌"
            })
        
        df_metrics = pd.DataFrame(metrics_data)
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)


def create_trades_display(trades_df, slug="", run_id=""):
    """Create enhanced trades display with charts"""
    if isinstance(trades_df, str):
        st.error(f"Trades Error: {trades_df}")
        return
    
    if trades_df.empty:
        st.warning("No trades found")
        return
    
    st.markdown("### 📈 Trading Performance")
    
    # Clean up the data
    if 'pnl' in trades_df.columns:
        trades_df['pnl'] = pd.to_numeric(trades_df['pnl'], errors='coerce')
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Trades", len(trades_df))
    
    if 'pnl' in trades_df.columns and not trades_df['pnl'].isna().all():
        total_pnl = trades_df['pnl'].sum()
        avg_pnl = trades_df['pnl'].mean()
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        win_rate = winning_trades / len(trades_df) * 100
        
        with col2:
            st.metric("Total P&L", f"${total_pnl:.2f}", delta=f"${avg_pnl:.2f}")
        with col3:
            st.metric("Winning Trades", f"{winning_trades}/{len(trades_df)}")
        with col4:
            st.metric("Win Rate", f"{win_rate:.1f}%")
        
        # P&L Chart
        if len(trades_df) > 1:
            trades_df['cumulative_pnl'] = trades_df['pnl'].fillna(0).cumsum()
            fig = px.line(trades_df, y='cumulative_pnl', 
                         title='Cumulative P&L Over Time',
                         labels={'cumulative_pnl': 'Cumulative P&L ($)', 'index': 'Trade Number'})
            fig.update_traces(line_color='green' if total_pnl > 0 else 'red')
            st.plotly_chart(fig, use_container_width=True, key=f"pnl_chart_{slug}_{run_id}")
    
    # Trades table with scrolling
    st.markdown("#### 📋 Trade Details")
    
    # Format the trades table for better display
    display_trades = trades_df.copy()
    
    # Clean up date formatting if needed
    if 'date' in display_trades.columns:
        # Handle the messy date format
        display_trades['date'] = display_trades['date'].astype(str).apply(
            lambda x: x.split('\n')[1].strip() if '\n' in x else x
        )
    
    # Color code P&L
    if 'pnl' in display_trades.columns:
        display_trades['pnl'] = display_trades['pnl'].apply(
            lambda x: f"${x:.2f}" if pd.notna(x) else "N/A"
        )
    
    # Display with scrolling (height limit)
    st.dataframe(
        display_trades, 
        use_container_width=True, 
        hide_index=True,
        height=400  # Scrollable height
    )


def create_stats_display(stats_df):
    """Create enhanced stats display"""
    if isinstance(stats_df, str):
        st.error(f"Stats Error: {stats_df}")
        return
    
    if stats_df.empty:
        st.warning("No statistics available")
        return
    
    st.markdown("### 📊 Performance Statistics")
    
    # Convert to key-value format if needed
    if len(stats_df.columns) >= 2:
        stats_dict = dict(zip(stats_df.iloc[:, 0], stats_df.iloc[:, 1]))
        
        # Display as metrics in columns
        num_cols = min(3, len(stats_dict))
        cols = st.columns(num_cols)
        
        for i, (metric, value) in enumerate(stats_dict.items()):
            with cols[i % num_cols]:
                st.metric(str(metric), str(value))


def create_download_section(run_dir, slug, run_id):
    """Create download section with all available files"""
    st.markdown("### 💾 Downloads")
    
    files_to_download = [
        ("evaluation.json", "📊 Evaluation Results"),
        ("trades.csv", "📈 Trade Data"),
        ("tearsheet.csv", "📋 Performance Summary"),
        ("stats.csv", "📊 Statistics"),
        ("tearsheet.html", "🌐 HTML Report"),
        ("trades.html", "🌐 HTML Trades"),
        ("settings.json", "⚙️ Run Settings")
    ]
    
    available_files = []
    for filename, description in files_to_download:
        file_path = run_dir / filename
        if file_path.exists():
            available_files.append((filename, description, file_path))
    
    if available_files:
        # Create download buttons in columns
        num_cols = min(3, len(available_files))
        cols = st.columns(num_cols)
        
        for i, (filename, description, file_path) in enumerate(available_files):
            with cols[i % num_cols]:
                st.download_button(
                    label=description,
                    data=file_path.read_bytes(),
                    file_name=f"{slug}_{run_id}_{filename}",
                    key=f"dl-{slug}-{run_id}-{filename}",
                    use_container_width=True
                )


def create_inline_report(run_dir, slug, run_id):
    """Create complete inline report for a strategy run"""
    
    # Header
    st.markdown(f"## 🎯 {slug.upper()} - Run {run_id}")
    st.markdown(f"**Path:** `{run_dir}`")
    
    # Load all data
    data = load_run_data(run_dir)
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Evaluation", "📈 Trades", "📊 Stats", "💾 Downloads", "⚙️ Settings"])
    
    with tab1:
        if 'evaluation' in data:
            create_evaluation_display(data['evaluation'])
            
            # Promotion controls
            promo_path = run_dir / "promotion.json"
            if isinstance(data['evaluation'], dict) and data['evaluation'].get('passed'):
                if promo_path.exists():
                    st.success("✅ Already promoted to demo")
                else:
                    if st.button("🚀 Promote to Demo", key=f"promote-{slug}-{run_id}"):
                        import datetime
                        promo = {
                            "environment": "demo",
                            "promoted_at": datetime.datetime.now().isoformat(),
                        }
                        promo_path.write_text(json.dumps(promo, indent=2) + "\n", encoding="utf-8")
                        st.success("🎉 Promotion recorded! Refresh to see changes.")
                        st.rerun()
        else:
            st.warning("No evaluation data available")
    
    with tab2:
        if 'trades' in data:
            create_trades_display(data['trades'], slug, run_id)
        else:
            st.warning("No trades data available")
    
    with tab3:
        if 'stats' in data:
            create_stats_display(data['stats'])
        else:
            st.warning("No statistics available")
    
    with tab4:
        create_download_section(run_dir, slug, run_id)
    
    with tab5:
        if 'settings' in data:
            st.markdown("### ⚙️ Run Configuration")
            if isinstance(data['settings'], dict):
                st.json(data['settings'])
            else:
                st.code(str(data['settings']), language="json")
        else:
            st.warning("No settings data available")


st.set_page_config(page_title="Algo Platform Runs", layout="wide")
st.title("Algo Platform — Runs Dashboard")

index_path = Path("logs") / "runs_index.json"
if not index_path.exists():
    st.info("No runs indexed yet. Generate one by running: python tools/index_runs.py")
else:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    st.write(f"Total runs: {len(data)}")

    # Summary header from SQLite if available
    try:
        with sqlite3.connect("logs/runs.db") as conn:
            row = conn.execute(
                "SELECT COUNT(1), SUM(CASE WHEN passed=1 THEN 1 ELSE 0 END) FROM runs"
            ).fetchone()
            if row:
                total, passed = row
                st.caption(f"Registry: {total} entries, {passed} passed")
    except Exception:
        pass
    for rec in data:
        run_dir = Path(rec["path"]) 
        # Surface pass/fail badge in the expander header if evaluation exists
        status_emoji = "🟡"
        eval_preview = run_dir / "evaluation.json"
        if eval_preview.exists():
            try:
                preview = json.loads(eval_preview.read_text(encoding="utf-8"))
                status_emoji = "✅" if preview.get("passed") else "❌"
            except Exception:
                status_emoji = "🟡"

        with st.expander(f"{rec['slug']} — {rec['run_id']} {status_emoji}"):
            run_dir = Path(rec["path"]) 
            
            # Create enhanced inline report
            create_inline_report(run_dir, rec['slug'], rec['run_id'])


