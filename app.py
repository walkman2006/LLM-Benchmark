"""
Multi-Criteria LLM Performance Analysis and Recommendation System
Data Science and Visualization (DSV) Project
Premium AI Analytics Platform UI/UX
"""

import datetime as dt
import hashlib
import json
import os
import re
import secrets
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------- Configuration & Theming
DATA_DIR = "user_data"
SAMPLE_DIR = "sample_data"
DB_FILE = "dsv_llm_analytics.db"

# High-contrast, modern AI analytics colorway
COLORWAY = [
    "#3B82F6",  # Electric Blue
    "#8B5CF6",  # Vibrant Purple
    "#10B981",  # Emerald Green
    "#F59E0B",  # Warm Amber
    "#EC4899",  # Neon Pink
    "#06B6D4",  # Cyan
    "#F97316",  # Orange
    "#6366F1",  # Indigo
    "#14B8A6",  # Teal
    "#E11D48",  # Rose
    "#84CC16",  # Lime
    "#A855F7",  # Violet
]

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

st.set_page_config(
    page_title="APEX LLM Analytics & Recommendation System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------- Premium Styling (CSS)
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

<style>
    /* Global Typography & Palette */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #E2E8F0;
    }
    
    .stApp {
        background-color: #0B0F19;
    }
    
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 4rem;
        max-width: 1480px;
    }
    
    /* Modern Scrollbars */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: #0B0F19;
    }
    ::-webkit-scrollbar-thumb {
        background: #1F2937;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #374151;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }
    
    .sidebar-brand-box {
        padding: 6px 0 16px 0;
        margin-bottom: 14px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .brand-title {
        font-size: 1.18rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(135deg, #60A5FA 0%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .brand-subtitle {
        font-size: 0.73rem;
        color: #94A3B8;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 3px;
    }
    
    .user-profile-badge {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 10px 12px;
        margin: 12px 0 18px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .user-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, #3B82F6, #8B5CF6);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .user-meta-name {
        font-size: 0.85rem;
        font-weight: 600;
        color: #F8FAFC;
    }
    .user-meta-role {
        font-size: 0.7rem;
        color: #38BDF8;
    }
    
    .sidebar-dataset-box {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid #1E293B;
        border-left: 3px solid #3B82F6;
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 16px;
    }
    
    /* Hero Header */
    .hero-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.6) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(12px);
        position: relative;
        overflow: hidden;
    }
    .hero-container::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, #3B82F6, #8B5CF6, #10B981);
    }
    .hero-title {
        font-size: 1.6rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-caption {
        font-size: 0.92rem;
        color: #94A3B8;
        margin-top: 6px;
        line-height: 1.5;
    }
    
    /* Bento Metric Cards */
    .bento-card {
        background: #111827;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px 22px;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        position: relative;
    }
    .bento-card:hover {
        border-color: rgba(96, 165, 250, 0.4);
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
    }
    .bento-label {
        font-size: 0.74rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .bento-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 6px;
        letter-spacing: -0.02em;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .bento-sub {
        font-size: 0.8rem;
        color: #38BDF8;
        margin-top: 4px;
        font-weight: 500;
    }
    
    /* Winner Banner */
    .winner-card {
        background: linear-gradient(135deg, rgba(30, 58, 95, 0.7) 0%, rgba(17, 24, 39, 0.95) 100%);
        border: 1px solid #3B82F6;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 12px 28px rgba(37, 99, 235, 0.2);
        position: relative;
    }
    
    /* Podium / Medal Highlights */
    .podium-card {
        background: #111827;
        border-radius: 12px;
        padding: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        text-align: center;
    }
    .podium-gold { border-top: 3px solid #F59E0B; }
    .podium-silver { border-top: 3px solid #94A3B8; }
    .podium-bronze { border-top: 3px solid #B45309; }
    
    /* Badges & Pills */
    .badge-pill {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-blue { background: rgba(59, 130, 246, 0.15); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.3); }
    .badge-purple { background: rgba(139, 92, 246, 0.15); color: #A78BFA; border: 1px solid rgba(139, 92, 246, 0.3); }
    .badge-green { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-amber { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.3); }
    
    /* Streamlit Custom UI Overrides */
    div.stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #0F172A;
        padding: 6px 8px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    div.stTabs [data-baseweb="tab"] {
        height: 38px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px;
        color: #94A3B8;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 0 16px;
        border: none;
    }
    div.stTabs [aria-selected="true"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
    }
    
    /* Upload Dropzone Container */
    div[data-testid="stFileUploader"] {
        background: #111827;
        border: 1.5px dashed rgba(255, 255, 255, 0.15);
        border-radius: 14px;
        padding: 16px;
        transition: border-color 0.2s ease;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #3B82F6;
    }
    
    /* Streamlit Buttons */
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.2);
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] > div,
    div[data-testid="stMultiselect"] > div,
    div[data-testid="stTextArea"] textarea {
        background-color: #111827 !important;
        color: #F8FAFC !important;
        border-color: #1F2937 !important;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }
    [data-testid="stCaptionContainer"], .stCaption {
        color: #94A3B8 !important;
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- Database & User Authentication
def get_db():
    return sqlite3.connect(DB_FILE, check_same_thread=False)


def init_database():
    with get_db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            salt TEXT NOT NULL,
            pw_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            name TEXT NOT NULL,
            path TEXT NOT NULL,
            n_models INTEGER NOT NULL,
            n_criteria INTEGER NOT NULL,
            lower_is_better TEXT NOT NULL,
            metadata_cols TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            dataset_id INTEGER NOT NULL,
            kind TEXT NOT NULL,
            params TEXT NOT NULL,
            result TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)


def hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 200_000).hex()


def register_user(username: str, password: str) -> str | None:
    username = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
        return "Username must be 3-32 characters (alphanumeric, _, ., -)."
    if len(password) < 6:
        return "Password must be at least 6 characters long."
    salt = secrets.token_hex(16)
    pw_hash = hash_password(password, salt)
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO users (username, salt, pw_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, salt, pw_hash, dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            )
        return None
    except sqlite3.IntegrityError:
        return "Username already exists. Please choose a different one."


def verify_login(username: str, password: str) -> bool:
    username = username.strip()
    with get_db() as conn:
        row = conn.execute("SELECT salt, pw_hash FROM users WHERE username = ?", (username,)).fetchone()
    if not row:
        return False
    salt, expected_hash = row
    return secrets.compare_digest(expected_hash, hash_password(password, salt))


def log_history(dataset_id: int, kind: str, params: dict, result: dict):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO analysis_history (username, dataset_id, kind, params, result, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                st.session_state.user,
                dataset_id,
                kind,
                json.dumps(params),
                json.dumps(result),
                dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )


# ----------------------------------------------------------------- Data Processing & Normalization
def read_uploaded_file(file_obj) -> pd.DataFrame:
    fname = file_obj.name.lower()
    if fname.endswith(".parquet"):
        return pd.read_parquet(file_obj)
    elif fname.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    else:
        return pd.read_csv(file_obj)


def auto_detect_columns(df: pd.DataFrame):
    """Smart heuristics to detect model name, numeric benchmarks, and negative metrics."""
    cols = df.columns.tolist()
    
    # 1. Detect Model Column
    model_col_candidates = [c for c in cols if any(k in str(c).lower() for k in ["model", "name", "llm", "system", "architecture"])]
    model_col = model_col_candidates[0] if model_col_candidates else cols[0]
    
    # 2. Detect numeric columns
    numeric_cols = []
    for c in cols:
        if c == model_col:
            continue
        valid_nums = pd.to_numeric(df[c], errors="coerce").notna().mean()
        if valid_nums > 0.5:
            numeric_cols.append(c)
            
    # 3. Detect "lower is better" criteria (latency, cost, perplexity, error, etc.)
    lower_is_better_defaults = []
    negative_keywords = ["latency", "cost", "price", "delay", "time", "ms", "seconds", "perplexity", "loss", "error", "p95", "p99"]
    for c in numeric_cols:
        c_lower = str(c).lower()
        if any(k in c_lower for k in negative_keywords):
            lower_is_better_defaults.append(c)
            
    return model_col, numeric_cols, lower_is_better_defaults


def build_wide_dataset(raw_df: pd.DataFrame, layout: str, model_col: str, 
                       score_cols=None, bench_col=None, metric_col=None, val_col=None):
    """Transform raw data into a clean (Models x Criteria) DataFrame."""
    df = raw_df.copy()
    df[model_col] = df[model_col].astype(str).str.strip()
    df = df[df[model_col].notna() & (df[model_col] != "") & (df[model_col].str.lower() != "nan")]
    
    if layout.startswith("Wide"):
        selected_cols = [model_col] + list(score_cols)
        w = df[selected_cols].copy()
        for c in score_cols:
            w[c] = pd.to_numeric(w[c], errors="coerce")
        result = w.groupby(model_col).mean(numeric_only=True)
    else:
        # Long format: pivot
        keep = [model_col, bench_col, val_col]
        if metric_col and metric_col != "(none)":
            keep.append(metric_col)
            key_series = df[bench_col].astype(str) + " · " + df[metric_col].astype(str)
        else:
            key_series = df[bench_col].astype(str)
            
        df["_composite_key"] = key_series
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        result = df.pivot_table(index=model_col, columns="_composite_key", values=val_col, aggfunc="mean")
        result.columns.name = None
        
    return result


def clean_dataset(df: pd.DataFrame, missing_strategy: str):
    """Handle missing values and report cleaning notes."""
    notes = []
    w = df.copy()
    
    # 1. Drop criteria with excessive missingness (> 60%)
    missing_ratio = w.isna().mean()
    high_missing = missing_ratio[missing_ratio > 0.6].index.tolist()
    if high_missing:
        w = w.drop(columns=high_missing)
        notes.append(f"Dropped {len(high_missing)} criteria with >60% missing data: {', '.join(high_missing)}")
        
    initial_nulls = int(w.isna().sum().sum())
    
    # 2. Impute or Drop
    if missing_strategy == "Drop models with missing values":
        w = w.dropna()
        dropped_count = len(df) - len(w)
        if dropped_count > 0:
            notes.append(f"Dropped {dropped_count} model(s) that had incomplete benchmark results.")
    elif missing_strategy == "Fill with column median":
        w = w.fillna(w.median())
        if initial_nulls > 0:
            notes.append(f"Imputed {initial_nulls} missing cell(s) using column median values.")
    elif missing_strategy == "Fill with column mean":
        w = w.fillna(w.mean())
        if initial_nulls > 0:
            notes.append(f"Imputed {initial_nulls} missing cell(s) using column mean values.")
    elif missing_strategy == "Fill with zero":
        w = w.fillna(0.0)
        if initial_nulls > 0:
            notes.append(f"Filled {initial_nulls} missing cell(s) with 0.0.")
            
    # Check for constant columns
    const_cols = [c for c in w.columns if w[c].nunique() <= 1]
    if const_cols:
        notes.append(f"Note: Column(s) {', '.join(const_cols)} have constant values across all models.")
        
    return w, notes


def normalize_scores(df: pd.DataFrame, metrics: list, lower_is_better: list) -> pd.DataFrame:
    """
    Min-Max scale each metric to 0-100 range across selected models.
    Inverts the scale if the metric is 'lower is better' (e.g. Latency, Cost).
    """
    out = df[metrics].astype(float).copy()
    for m in metrics:
        col = out[m]
        c_min, c_max = col.min(), col.max()
        if c_max > c_min:
            scaled = (col - c_min) / (c_max - c_min) * 100.0
        else:
            scaled = pd.Series(50.0, index=col.index)
            
        if m in lower_is_better:
            out[m] = 100.0 - scaled
        else:
            out[m] = scaled
    return out


def compute_topsis(df_norm: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Compute TOPSIS (Technique for Order Preference by Similarity to Ideal Solution).
    df_norm: Min-Max normalized matrix (0-100, where higher is always better).
    weights: normalized weights summing to 1.
    """
    weighted = df_norm.mul(weights, axis=1)
    ideal_best = weighted.max(axis=0)
    ideal_worst = weighted.min(axis=0)
    
    d_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))
    
    denom = d_best + d_worst
    score = np.where(denom > 0, (d_worst / denom) * 100.0, 50.0)
    return pd.Series(score, index=df_norm.index).sort_values(ascending=False)


# ----------------------------------------------------------------- Chart Styling & Generators
def apply_plotly_theme(fig: go.Figure, height: int = 480) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=25, r=25, t=50, b=25),
        colorway=COLORWAY,
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color="#E2E8F0"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.25,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(15, 23, 42, 0.7)",
            bordercolor="rgba(255, 255, 255, 0.08)",
            borderwidth=1,
            font=dict(size=11)
        )
    )
    fig.update_xaxes(gridcolor="#1F2937", zerolinecolor="#374151")
    fig.update_yaxes(gridcolor="#1F2937", zerolinecolor="#374151")
    return fig


def plot_radar(df_values: pd.DataFrame, models: list, metrics: list, title: str, range_limit=None) -> go.Figure:
    fig = go.Figure()
    for idx, model in enumerate(models):
        vals = df_values.loc[model, metrics].fillna(0).tolist()
        r_vals = vals + [vals[0]]
        theta_vals = list(metrics) + [metrics[0]]
        color = COLORWAY[idx % len(COLORWAY)]
        
        fig.add_trace(go.Scatterpolar(
            r=r_vals,
            theta=theta_vals,
            fill="toself",
            name=model,
            line=dict(color=color, width=2.5),
            opacity=0.6
        ))
        
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        polar=dict(
            bgcolor="rgba(17, 24, 39, 0.4)",
            radialaxis=dict(
                visible=True,
                range=range_limit,
                gridcolor="#1F2937",
                linecolor="#374151",
                tickfont=dict(size=10, color="#94A3B8")
            ),
            angularaxis=dict(
                gridcolor="#1F2937",
                linecolor="#374151",
                tickfont=dict(size=11, color="#E2E8F0")
            )
        )
    )
    return apply_plotly_theme(fig, height=520)


def generate_html_report(dataset_name: str, task_name: str, sections: list) -> str:
    timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_parts = [f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>LLM Multi-Criteria Analysis Report</title>
        <style>
            body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                    margin: 40px; background: #0F172A; color: #F8FAFC; line-height: 1.5; }}
            .header {{ border-bottom: 2px solid #3B82F6; padding-bottom: 16px; margin-bottom: 30px; }}
            h1 {{ margin: 0; color: #60A5FA; font-size: 26px; }}
            .meta {{ color: #94A3B8; font-size: 13px; margin-top: 6px; }}
            h2 {{ color: #E2E8F0; font-size: 19px; border-left: 4px solid #3B82F6; padding-left: 10px; margin-top: 40px; }}
            table {{ border-collapse: collapse; width: 100%; margin: 16px 0; background: #111827; border-radius: 8px; overflow: hidden; }}
            th {{ background: #1E293B; color: #F8FAFC; padding: 10px 14px; text-align: left; font-size: 13px; }}
            td {{ padding: 10px 14px; border-top: 1px solid #1F2937; font-size: 13px; color: #CBD5E1; }}
            tr:hover {{ background: #1E293B; }}
            .footer {{ margin-top: 50px; padding-top: 20px; border-top: 1px solid #1E293B; font-size: 12px; color: #64748B; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>APEX Multi-Criteria LLM Performance Analysis Report</h1>
            <div class="meta">Dataset: <strong>{dataset_name}</strong> | Scope: <strong>{task_name}</strong> | Generated: {timestamp}</div>
        </div>
    """]
    
    for title, content in sections:
        html_parts.append(f"<h2>{title}</h2>")
        if isinstance(content, go.Figure):
            html_parts.append(content.to_html(full_html=False, include_plotlyjs="cdn"))
        elif isinstance(content, pd.DataFrame):
            html_parts.append(content.to_html(classes="styled-table", float_format=lambda x: f"{x:.2f}"))
        else:
            html_parts.append(f"<p>{content}</p>")
            
    html_parts.append("""
        <div class="footer">
            Generated dynamically by APEX LLM Analytics & Recommendation System. All evaluation metrics derived from uploaded benchmark data.
        </div>
    </body>
    </html>
    """)
    return "".join(html_parts)


# ----------------------------------------------------------------- PAGE 1: Overview
def render_overview_page(meta: dict, df: pd.DataFrame):
    st.markdown(f"""
    <div class="hero-container">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div>
                <h1 class="hero-title">⚡ Intelligence Overview & Performance Pulse</h1>
                <div class="hero-caption">
                    Analyzing active benchmark repository <span class="badge-pill badge-blue">{meta['name']}</span>
                    &nbsp;·&nbsp; Standardized across <strong>{df.shape[1]}</strong> multi-criteria evaluation dimensions.
                </div>
            </div>
            <div style="text-align: right;">
                <span class="badge-pill badge-green">LIVE REPOSITORY</span>
                <div style="font-size: 0.72rem; color: #64748B; margin-top: 4px;">Synchronized via SQLite</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    lower = meta["lower"]
    norm = normalize_scores(df, list(df.columns), lower)
    composite = norm.mean(axis=1).sort_values(ascending=False)
    
    # Bento KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="bento-card">
            <div class="bento-label">
                <span>Evaluated Models</span>
                <span class="badge-pill badge-blue">TOTAL</span>
            </div>
            <div class="bento-value">{len(df)}</div>
            <div class="bento-sub">Active in benchmark pool</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="bento-card">
            <div class="bento-label">
                <span>Benchmark Criteria</span>
                <span class="badge-pill badge-purple">{len(lower)} INVERTED</span>
            </div>
            <div class="bento-value">{df.shape[1]}</div>
            <div class="bento-sub">Evaluation dimensions</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="bento-card" style="border-top: 3px solid #F59E0B;">
            <div class="bento-label">
                <span>Top Overall Model</span>
                <span class="badge-pill badge-amber">RANK #1</span>
            </div>
            <div class="bento-value" style="font-size: 1.55rem; color: #FBBF24;">🏆 {composite.index[0]}</div>
            <div class="bento-sub">Score: {composite.iloc[0]:.1f} / 100</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        runner_up = composite.index[1] if len(composite) > 1 else "None"
        margin = (composite.iloc[0] - composite.iloc[1]) if len(composite) > 1 else 0
        st.markdown(f"""
        <div class="bento-card">
            <div class="bento-label">
                <span>Runner-Up Model</span>
                <span class="badge-pill badge-blue">RANK #2</span>
            </div>
            <div class="bento-value" style="font-size: 1.55rem;">🥈 {runner_up}</div>
            <div class="bento-sub">Victory Delta: -{margin:.1f} pts</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    
    # Leaderboard & Benchmark Summary Grid
    col_chart, col_side = st.columns([1.6, 1])
    with col_chart:
        st.markdown("### 🏆 Composite Performance Leaderboard")
        st.caption("Normalized mean score (0-100) combining reasoning, knowledge, code, and inverted efficiency costs:")
        comp_df = composite.sort_values(ascending=True).reset_index()
        comp_df.columns = ["Model", "Composite Score"]
        
        fig_bar = px.bar(
            comp_df,
            x="Composite Score",
            y="Model",
            orientation="h",
            color="Composite Score",
            color_continuous_scale="Blues",
            text_auto=".1f"
        )
        fig_bar.update_layout(xaxis=dict(range=[0, 105]))
        st.plotly_chart(apply_plotly_theme(fig_bar, max(380, 38 * len(composite))), use_container_width=True)
        
    with col_side:
        st.markdown("### 📋 Evaluation Dimensions Profile")
        st.caption("Benchmark metrics identified in this dataset with boundary statistics:")
        crit_summary = pd.DataFrame({
            "Direction": ["🔻 Lower Better" if c in lower else "🔺 Higher Better" for c in df.columns],
            "Mean": df.mean(),
            "Min": df.min(),
            "Max": df.max()
        })
        st.dataframe(crit_summary.style.format({"Mean": "{:.1f}", "Min": "{:.1f}", "Max": "{:.1f}"}), use_container_width=True)
        
        # Quick Action Cards
        st.markdown("""
        <div style="background: #111827; border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 16px; margin-top: 14px;">
            <div style="font-weight: 700; color: #F8FAFC; font-size: 0.9rem; margin-bottom: 8px;">🚀 Quick Workflow Launchpad</div>
            <div style="color: #94A3B8; font-size: 0.82rem; line-height: 1.6;">
                • Navigate to <strong>Compare models</strong> to generate interactive radar polygons and Pareto frontiers.<br>
                • Navigate to <strong>Recommendation</strong> to apply TOPSIS / WSM weighted decision matrices.<br>
                • Navigate to <strong>Dataset Explorer</strong> to filter distributions and analyze correlations.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ----------------------------------------------------------------- PAGE 2: Upload Dataset
def render_upload_page():
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">📁 Ingestion Studio & Schema Validator</h1>
        <div class="hero-caption">
            Upload custom benchmark datasets in CSV, Parquet, or Excel format.
            Every visualization, statistical distribution, and recommendation is calculated dynamically from your data.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sample Benchmark Loader Expander
    with st.expander("⚡ Need benchmark data to test? Click here to load sample datasets or download templates", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Option A: Load OpenLLM v2 Leaderboard Sample**")
            st.caption("12 flagship LLMs (Claude 3.5, GPT-4o, Gemini 1.5, Llama-3.1, Qwen2.5, DeepSeek) evaluated on MMLU-Pro, GSM8K, MATH, HumanEval, GPQA, IFEval, Latency, and Cost.")
            if st.button("🚀 Load Sample OpenLLM Dataset Now", type="secondary", use_container_width=True):
                sample_path = os.path.join(SAMPLE_DIR, "llm_benchmarks_wide.csv")
                if os.path.exists(sample_path):
                    sample_df = pd.read_csv(sample_path)
                    lower_cols = ["Latency_ms", "Cost_per_1M_Tokens"]
                    num_cols = ["MMLU_Pro", "GSM8K", "MATH_Benchmark", "HumanEval", "GPQA", "IFEval", "Latency_ms", "Cost_per_1M_Tokens"]
                    wide = sample_df.set_index("model")[num_cols]
                    save_path = os.path.join(DATA_DIR, f"{st.session_state.user}_sample_openllm.parquet")
                    wide.reset_index().to_parquet(save_path, index=False)
                    with get_db() as conn:
                        conn.execute(
                            "INSERT INTO datasets (username, name, path, n_models, n_criteria, lower_is_better, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (st.session_state.user, "Sample OpenLLM Benchmarks", save_path, wide.shape[0], wide.shape[1], json.dumps(lower_cols), dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                        )
                    st.success("Sample dataset successfully loaded! Activating workspace...")
                    st.rerun()
                else:
                    st.error("Sample dataset file not found.")
                    
        with c2:
            st.markdown("**Option B: Download Ready-to-Use CSV Templates**")
            st.caption("Use these schemas to format your own benchmark evaluation outputs.")
            wide_sample_path = os.path.join(SAMPLE_DIR, "llm_benchmarks_wide.csv")
            long_sample_path = os.path.join(SAMPLE_DIR, "llm_benchmarks_long.csv")
            if os.path.exists(wide_sample_path):
                with open(wide_sample_path, "rb") as f_wide:
                    st.download_button("⬇ Download Wide Template (CSV)", f_wide.read(), "sample_llm_benchmarks_wide.csv", "text/csv", use_container_width=True)
            if os.path.exists(long_sample_path):
                with open(long_sample_path, "rb") as f_long:
                    st.download_button("⬇ Download Long Template (CSV)", f_long.read(), "sample_llm_benchmarks_long.csv", "text/csv", use_container_width=True)

    st.write("")
    uploaded_file = st.file_uploader(
        "Drop your CSV, Parquet, or Excel benchmark dataset here",
        type=["csv", "parquet", "xlsx", "xls"],
        help="Upload benchmark scores containing model names and evaluation criteria."
    )
    
    if not uploaded_file:
        st.info("👆 Drag and drop your benchmark dataset file above to trigger automated validation.")
        return

    try:
        raw_df = read_uploaded_file(uploaded_file)
    except Exception as e:
        st.error(f"Failed to parse uploaded file: {e}")
        return

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    raw_df = raw_df.dropna(how="all")

    # Data Quality Bento Grid
    p1, p2, p3, p4 = st.columns(4)
    p1.markdown(f"""
    <div class="bento-card">
        <div class="bento-label">Dataset Records</div>
        <div class="bento-value">{len(raw_df)}</div>
        <div class="bento-sub">Total rows parsed</div>
    </div>
    """, unsafe_allow_html=True)
    
    p2.markdown(f"""
    <div class="bento-card">
        <div class="bento-label">Identified Columns</div>
        <div class="bento-value">{raw_df.shape[1]}</div>
        <div class="bento-sub">Features in schema</div>
    </div>
    """, unsafe_allow_html=True)
    
    dup_count = int(raw_df.duplicated().sum())
    p3.markdown(f"""
    <div class="bento-card">
        <div class="bento-label">Duplicate Rows</div>
        <div class="bento-value" style="color: {'#EF4444' if dup_count > 0 else '#10B981'};">{dup_count}</div>
        <div class="bento-sub">Exact redundant records</div>
    </div>
    """, unsafe_allow_html=True)
    
    null_count = int(raw_df.isna().sum().sum())
    p4.markdown(f"""
    <div class="bento-card">
        <div class="bento-label">Missing Values</div>
        <div class="bento-value" style="color: {'#F59E0B' if null_count > 0 else '#10B981'};">{null_count}</div>
        <div class="bento-sub">Across all cells</div>
    </div>
    """, unsafe_allow_html=True)

    # 1. Preview
    st.subheader("1. Ingested Dataset Preview")
    st.dataframe(raw_df.head(15), use_container_width=True)

    # 2. Automated Inspection & Column Profiler
    st.subheader("2. Automated Column Profiler & Quality Metrics")
    col_info = pd.DataFrame({
        "Data Type": raw_df.dtypes.astype(str),
        "Null Count": raw_df.isna().sum(),
        "Null %": (raw_df.isna().mean() * 100).round(1),
        "Unique Values": raw_df.nunique()
    })
    st.dataframe(col_info.T, use_container_width=True)

    # 3. Schema Configuration
    st.subheader("3. Schema Mapping & Imputation Configuration")
    detected_model, detected_nums, detected_lowers = auto_detect_columns(raw_df)
    
    layout = st.radio(
        "Dataset Structural Layout",
        ["Wide (One row per model, one column per benchmark/score)", 
         "Long (One row per model × benchmark evaluation)"],
        horizontal=True
    )
    
    all_cols = raw_df.columns.tolist()
    
    model_col = st.selectbox(
        "Model Identifier Column",
        all_cols,
        index=all_cols.index(detected_model) if detected_model in all_cols else 0
    )
    
    mapping_kwargs = {}
    if layout.startswith("Wide"):
        eligible_scores = [c for c in detected_nums if c != model_col]
        selected_scores = st.multiselect(
            "Benchmark Score Columns to Include in Evaluation",
            eligible_scores,
            default=eligible_scores
        )
        mapping_kwargs["score_cols"] = selected_scores
    else:
        c_bench, c_metric, c_val = st.columns(3)
        mapping_kwargs["bench_col"] = c_bench.selectbox("Benchmark / Task Column", [c for c in all_cols if c != model_col])
        metric_opts = ["(none)"] + [c for c in all_cols if c not in (model_col, mapping_kwargs["bench_col"])]
        mapping_kwargs["metric_col"] = c_metric.selectbox("Sub-Metric Column (Optional)", metric_opts)
        mapping_kwargs["val_col"] = c_val.selectbox("Score Value Column", detected_nums or all_cols)

    missing_strategy = st.selectbox(
        "Missing Value Treatment Strategy",
        [
            "Fill with column median",
            "Fill with column mean",
            "Fill with zero",
            "Drop models with missing values"
        ]
    )

    try:
        wide_df = build_wide_dataset(raw_df, layout, model_col, **mapping_kwargs)
        cleaned_df, cleaning_notes = clean_dataset(wide_df, missing_strategy)
    except Exception as e:
        st.error(f"Error during schema transformation: {e}")
        return

    # Inverted Criteria Selection
    default_lower_sel = [c for c in detected_lowers if c in cleaned_df.columns]
    lower_is_better = st.multiselect(
        "Criteria where LOWER is better (e.g. Latency, Cost, Perplexity, Error Rate)",
        cleaned_df.columns.tolist(),
        default=default_lower_sel,
        help="Inverted criteria are automatically normalized so that superior efficiency reflects as a higher score."
    )

    # Cleaned Dataset Validation
    st.subheader("4. Cleaned Dataset Validation Status")
    issues = list(cleaning_notes)
    if cleaned_df.shape[0] < 2:
        issues.append("CRITICAL: Fewer than 2 models remaining after cleaning. At least 2 models are needed for comparison.")
    if cleaned_df.shape[1] < 1:
        issues.append("CRITICAL: No numeric criteria columns identified.")
    
    for issue in issues or ["No validation issues detected! Dataset is clean, structured, and ready."]:
        if issue.startswith("CRITICAL"):
            st.error(issue)
        elif issue.startswith("Dropped"):
            st.warning(issue)
        else:
            st.info(issue)

    st.dataframe(cleaned_df, use_container_width=True)

    # Save to user workspace
    dataset_name = st.text_input("Name this dataset in your workspace", value=os.path.splitext(uploaded_file.name)[0])
    can_save = cleaned_df.shape[0] >= 2 and cleaned_df.shape[1] >= 1 and dataset_name.strip()

    if st.button("💾 Save and Activate Dataset", type="primary", disabled=not can_save, use_container_width=True):
        file_hash = secrets.token_hex(4)
        save_path = os.path.join(DATA_DIR, f"{st.session_state.user}_{file_hash}.parquet")
        
        save_copy = cleaned_df.copy()
        save_copy.index.name = "model"
        save_copy.reset_index().to_parquet(save_path, index=False)
        
        with get_db() as conn:
            conn.execute(
                "INSERT INTO datasets (username, name, path, n_models, n_criteria, lower_is_better, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    st.session_state.user,
                    dataset_name.strip(),
                    save_path,
                    save_copy.shape[0],
                    save_copy.shape[1],
                    json.dumps(lower_is_better),
                    dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                )
            )
        st.success(f"Dataset '{dataset_name}' saved to your workspace! Activating...")
        st.rerun()


# ----------------------------------------------------------------- PAGE 3: Compare Models
def render_compare_page(meta: dict, df: pd.DataFrame):
    st.markdown(f"""
    <div class="hero-container">
        <h1 class="hero-title">⚖️ Multi-Model Analytical Comparison Arena</h1>
        <div class="hero-caption">
            Interactively select models and benchmark criteria from <span class="badge-pill badge-blue">{meta['name']}</span>
            to examine multi-axial radar profiles, heatmaps, distributions, and Pareto efficiency frontiers.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    lower = meta["lower"]
    
    # Interactive Model & Metric Selectors
    card_col1, card_col2 = st.columns(2)
    with card_col1:
        st.markdown("**1. Select Candidate LLMs**")
        all_models = df.index.tolist()
        c_m1, c_m2 = st.columns(2)
        sel_all_models = c_m1.checkbox("Select All Models", value=False, key="chk_all_m")
        top_5_models = c_m2.checkbox("Top 5 Models Preset", value=True if not sel_all_models else False, key="chk_top5_m")
        
        if sel_all_models:
            default_models = all_models
        elif top_5_models:
            default_models = all_models[:min(5, len(all_models))]
        else:
            default_models = all_models[:min(3, len(all_models))]
            
        models = st.multiselect("Candidate Models", all_models, default=default_models)
        
    with card_col2:
        st.markdown("**2. Select Benchmark Criteria**")
        all_metrics = df.columns.tolist()
        c_c1, _ = st.columns(2)
        sel_all_criteria = c_c1.checkbox("Select All Criteria", value=True, key="chk_all_c")
        default_metrics = all_metrics if sel_all_criteria else all_metrics[:min(6, len(all_metrics))]
        metrics = st.multiselect("Benchmark Criteria", all_metrics, default=default_metrics)

    if len(models) < 2 or not metrics:
        st.warning("⚠️ Please select at least two models and one benchmark criterion to compare.")
        return

    # Data Slices
    raw_sub = df.loc[models, metrics]
    norm_sub = normalize_scores(df, metrics, lower).loc[models]
    
    composite_rank = norm_sub.mean(axis=1).sort_values(ascending=False).rename("Composite Score")
    leaderboard = composite_rank.to_frame()
    leaderboard["Rank"] = np.arange(1, len(leaderboard) + 1)

    # Visual Analytics Panels
    tabs = st.tabs([
        "🕸️ Radar Capabilities", 
        "📊 Grouped Bars", 
        "🔥 Matrix Heatmap", 
        "🏆 Podium & Champions", 
        "📈 Statistical Analysis",
        "⚖️ Pareto Efficiency Frontier"
    ])
    
    fig_radar = fig_bar = fig_heat = None

    # Tab 1: Radar Chart
    with tabs[0]:
        st.markdown("### Multi-Axial Capability Polygon")
        st.caption("Visually inspect strengths and weaknesses across all selected benchmarks simultaneously.")
        r_mode = st.radio("Radar Scaling", ["Normalized (0-100 Standardized)", "Raw Scores"], horizontal=True)
        if r_mode.startswith("Normalized"):
            fig_radar = plot_radar(norm_sub, models, metrics, "Normalized Multi-Criteria Performance Profile", [0, 100])
        else:
            min_val = float(np.nanmin(raw_sub.values)) * 0.95
            max_val = float(np.nanmax(raw_sub.values)) * 1.05
            fig_radar = plot_radar(df, models, metrics, "Raw Score Multi-Criteria Profile", [min_val, max_val])
        st.plotly_chart(fig_radar, use_container_width=True)

    # Tab 2: Grouped Bar Chart
    with tabs[1]:
        st.markdown("### Direct Benchmark Score Comparisons")
        bar_group = st.radio("Group Bars By", ["Metric / Benchmark", "Model"], horizontal=True)
        long_data = raw_sub.reset_index().melt(id_vars="model", var_name="Benchmark", value_name="Score")
        
        if bar_group.startswith("Metric"):
            fig_bar = px.bar(
                long_data,
                x="Benchmark",
                y="Score",
                color="model",
                barmode="group",
                text_auto=".1f",
                title="Direct Metric Comparison Across Models"
            )
        else:
            fig_bar = px.bar(
                long_data,
                x="model",
                y="Score",
                color="Benchmark",
                barmode="group",
                text_auto=".1f",
                title="Model Performance Broken Down by Benchmark"
            )
        st.plotly_chart(apply_plotly_theme(fig_bar), use_container_width=True)

    # Tab 3: Heatmap
    with tabs[2]:
        st.markdown("### Normalized Performance Matrix")
        st.caption("Colors represent normalized scores (0-100) where green/yellow indicates peak performance. In-cell numbers indicate exact raw benchmark results.")
        fig_heat = go.Figure(data=go.Heatmap(
            z=norm_sub.values,
            x=metrics,
            y=models,
            colorscale="Viridis",
            zmin=0,
            zmax=100,
            text=raw_sub.values,
            texttemplate="%{text:.1f}",
            colorbar=dict(title="Norm.<br>Score")
        ))
        fig_heat.update_layout(
            title="Performance Heatmap (Cell Color = Normalized Score, Number = Raw Value)",
            xaxis_title="Benchmark Dimensions",
            yaxis_title="Models"
        )
        st.plotly_chart(apply_plotly_theme(fig_heat, max(340, 60 * len(models))), use_container_width=True)

    # Tab 4: Podium & Champions
    with tabs[3]:
        st.markdown("### Top Performers & Domain Champions")
        
        # Podium Row
        if len(composite_rank) >= 3:
            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                st.markdown(f"""
                <div class="podium-card podium-silver">
                    <div style="font-size: 1.8rem;">🥈</div>
                    <div style="font-weight: 700; color: #F8FAFC; margin-top: 4px;">{composite_rank.index[1]}</div>
                    <div style="color: #94A3B8; font-size: 0.85rem;">Rank 2 · Score: {composite_rank.iloc[1]:.1f}</div>
                </div>
                """, unsafe_allow_html=True)
            with p_col2:
                st.markdown(f"""
                <div class="podium-card podium-gold" style="background: rgba(30, 58, 95, 0.4);">
                    <div style="font-size: 2.2rem;">🥇</div>
                    <div style="font-weight: 800; color: #FBBF24; font-size: 1.1rem; margin-top: 4px;">{composite_rank.index[0]}</div>
                    <div style="color: #38BDF8; font-size: 0.9rem; font-weight: 600;">Overall Champion · {composite_rank.iloc[0]:.1f}</div>
                </div>
                """, unsafe_allow_html=True)
            with p_col3:
                st.markdown(f"""
                <div class="podium-card podium-bronze">
                    <div style="font-size: 1.8rem;">🥉</div>
                    <div style="font-weight: 700; color: #F8FAFC; margin-top: 4px;">{composite_rank.index[2]}</div>
                    <div style="color: #94A3B8; font-size: 0.85rem;">Rank 3 · Score: {composite_rank.iloc[2]:.1f}</div>
                </div>
                """, unsafe_allow_html=True)
                
        st.write("")
        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.markdown("**Composite Ranking Table**")
            st.dataframe(leaderboard.style.format({"Composite Score": "{:.2f}"}), use_container_width=True)
            
        with c_right:
            st.markdown("**Best-in-Class Domain Champions**")
            st.caption("Top-scoring model for each individual criterion:")
            champion_dict = {}
            for m in metrics:
                if m in lower:
                    best_model = raw_sub[m].idxmin()
                    best_score = raw_sub[m].min()
                else:
                    best_model = raw_sub[m].idxmax()
                    best_score = raw_sub[m].max()
                champion_dict[m] = {"Champion Model": best_model, "Score": best_score}
                
            champ_df = pd.DataFrame(champion_dict).T
            st.dataframe(champ_df.style.format({"Score": "{:.2f}"}), use_container_width=True)

    # Tab 5: Statistical Analysis
    with tabs[4]:
        st.markdown("### Descriptive & Statistical Distributions")
        metric_stats = raw_sub.describe().T[["mean", "std", "min", "50%", "max"]].rename(columns={"50%": "median"})
        metric_stats["range"] = metric_stats["max"] - metric_stats["min"]
        
        st.markdown("**Metric Summary Statistics**")
        st.dataframe(metric_stats.style.format("{:.2f}"), use_container_width=True)
        
        if len(models) >= 3 and len(metrics) >= 2:
            st.write("")
            st.markdown("**Inter-Metric Pearson Correlation**")
            st.caption("Reveals co-variance between benchmark tasks:")
            corr = raw_sub.corr()
            fig_corr = px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, text_auto=".2f")
            st.plotly_chart(apply_plotly_theme(fig_corr, 400), use_container_width=True)
            
        st.markdown("**Benchmark Score Dispersion Boxplots**")
        fig_box = px.box(long_data, x="Benchmark", y="Score", points="all", color="Benchmark")
        st.plotly_chart(apply_plotly_theme(fig_box, 380), use_container_width=True)

    # Tab 6: Pareto Frontier
    with tabs[5]:
        st.markdown("### Pareto Efficiency & Trade-Off Frontier")
        st.caption("Locate dominant models where no rival provides both superior accuracy AND lower latency/cost.")
        
        cost_or_latency_candidates = [m for m in metrics if m in lower] or [m for m in df.columns if m in lower]
        perf_candidates = [m for m in metrics if m not in lower]
        
        if cost_or_latency_candidates and perf_candidates:
            col_x, col_y = st.columns(2)
            x_axis = col_x.selectbox("Efficiency Axis (Lower is Better)", cost_or_latency_candidates)
            y_axis = col_y.selectbox("Performance Axis (Higher is Better)", perf_candidates)
            
            pareto_data = raw_sub[[y_axis, x_axis]].dropna()
            
            pareto_pts = []
            for m_i, row_i in pareto_data.iterrows():
                dominated = False
                for m_j, row_j in pareto_data.iterrows():
                    if m_i != m_j:
                        if row_j[y_axis] >= row_i[y_axis] and row_j[x_axis] <= row_i[x_axis] and (row_j[y_axis] > row_i[y_axis] or row_j[x_axis] < row_i[x_axis]):
                            dominated = True
                            break
                if not dominated:
                    pareto_pts.append(m_i)
                    
            fig_scatter = px.scatter(
                pareto_data.reset_index(),
                x=x_axis,
                y=y_axis,
                text="model",
                color="model",
                size=[14 if m in pareto_pts else 8 for m in pareto_data.index],
                title=f"Efficiency Frontier: {y_axis} vs {x_axis}"
            )
            fig_scatter.update_traces(textposition="top center")
            st.plotly_chart(apply_plotly_theme(fig_scatter, 450), use_container_width=True)
            
            st.success(f"🌟 **Pareto-Optimal Models**: {', '.join(pareto_pts)} form the dominant efficiency boundary.")
        else:
            st.info("Include at least one performance metric and one inverted metric (e.g. Latency or Cost) to visualize the Pareto frontier.")

    # Action Toolbar
    st.divider()
    b1, b2, b3, _ = st.columns([1.2, 1.2, 1.2, 2.5])
    
    if b1.button("💾 Save Comparison Snapshot", use_container_width=True):
        log_history(
            meta["id"],
            "comparison",
            {"models": models, "metrics": metrics},
            leaderboard["Composite Score"].round(2).to_dict()
        )
        st.toast("✅ Comparison snapshot saved to your analysis history!")
        
    export_df = raw_sub.join(leaderboard)
    b2.download_button(
        "⬇ Export Results CSV",
        export_df.to_csv().encode("utf-8"),
        "llm_comparison_results.csv",
        "text/csv",
        use_container_width=True
    )
    
    html_report = generate_html_report(
        meta["name"],
        "Comprehensive Model Comparison",
        [
            ("Selected Models & Raw Scores", raw_sub),
            ("Leaderboard Ranking", leaderboard),
            ("Category Champions", champ_df),
            ("Benchmark Statistics", metric_stats),
            ("Radar Comparison Profile", fig_radar) if fig_radar else ("Radar", "N/A"),
            ("Direct Bar Comparison", fig_bar) if fig_bar else ("Bar", "N/A")
        ]
    )
    b3.download_button(
        "⬇ Export Standalone HTML Report",
        html_report.encode("utf-8"),
        "llm_comparison_report.html",
        "text/html",
        use_container_width=True
    )


# ----------------------------------------------------------------- PAGE 4: Recommendation Engine (MCDM)
def render_recommend_page(meta: dict, df: pd.DataFrame):
    st.markdown(f"""
    <div class="hero-container">
        <h1 class="hero-title">🎯 Multi-Criteria Decision Making (MCDM) Recommender</h1>
        <div class="hero-caption">
            Align evaluation dimensions with real deployment objectives. Use <strong>Weighted Sum Model (WSM)</strong>
            or <strong>TOPSIS</strong> to identify mathematically optimal model recommendations.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    lower = meta["lower"]
    
    # Task Presets
    task_presets = {
        "Custom Objective": {},
        "Software Engineering & Code Generation": {"HumanEval": 10, "MATH_Benchmark": 8, "GSM8K": 7, "Latency_ms": 5, "Cost_per_1M_Tokens": 4},
        "Customer Support & Interactive Chatbot": {"IFEval": 10, "Latency_ms": 9, "Cost_per_1M_Tokens": 8, "MMLU_Pro": 5},
        "Scientific Research & Complex Reasoning": {"GPQA": 10, "MMLU_Pro": 9, "MATH_Benchmark": 9, "GSM8K": 8},
        "High-Throughput Production Pipeline": {"Cost_per_1M_Tokens": 10, "Latency_ms": 10, "IFEval": 8, "MMLU_Pro": 6}
    }
    
    c_preset, c_method = st.columns([1.5, 1])
    selected_preset = c_preset.selectbox("Deployment Task Archetype", list(task_presets.keys()))
    mcdm_method = c_method.selectbox(
        "Decision Algorithm", 
        ["Weighted Sum Model (WSM)", "TOPSIS (Ideal Solution Proximity)"],
        help="WSM sums linear weighted normalized criteria. TOPSIS computes Euclidean distance to ideal-best vs ideal-worst."
    )
    
    custom_task_name = st.text_input("Use Case Description", value=selected_preset if selected_preset != "Custom Objective" else "Custom LLM Production Deployment")
    
    all_metrics = df.columns.tolist()
    preset_weights = task_presets.get(selected_preset, {})
    
    sel_models = st.multiselect("Candidate Models Pool", df.index.tolist(), default=df.index.tolist())
    sel_metrics = st.multiselect("Evaluation Dimensions Included", all_metrics, default=all_metrics)
    
    if len(sel_models) < 2 or not sel_metrics:
        st.warning("⚠️ Select at least two candidate models and one evaluation criterion.")
        return
        
    st.markdown("### 🎚️ Criterion Importance Weights (0 = Ignore, 10 = Mission Critical)")
    weight_cols = st.columns(min(4, len(sel_metrics)))
    weights = {}
    
    for i, metric in enumerate(sel_metrics):
        col = weight_cols[i % len(weight_cols)]
        default_w = preset_weights.get(metric, 5)
        weights[metric] = col.slider(
            f"{metric} {'(Inv)' if metric in lower else ''}",
            min_value=0,
            max_value=10,
            value=default_w,
            key=f"slider_{meta['id']}_{metric}"
        )
        
    total_weight = sum(weights.values())
    if total_weight == 0:
        st.error("Please allocate a weight greater than 0 to at least one criterion.")
        return
        
    normalized_weights = pd.Series(weights) / total_weight
    norm_matrix = normalize_scores(df, sel_metrics, lower).loc[sel_models]
    
    if "TOPSIS" in mcdm_method:
        scores = compute_topsis(norm_matrix, normalized_weights)
    else:
        contributions = norm_matrix.mul(normalized_weights, axis=1)
        scores = contributions.sum(axis=1).sort_values(ascending=False)

    top_model = scores.index[0]
    runner_up = scores.index[1] if len(scores) > 1 else None
    delta = (scores.iloc[0] - scores.iloc[1]) if runner_up else 0
    
    # Winner Showcase Box
    st.markdown(f"""
    <div class="winner-card">
        <div class="bento-label" style="color: #60A5FA;">Recommended Model for: {custom_task_name}</div>
        <div style="font-size: 2.2rem; font-weight: 800; color: #F8FAFC; margin-top: 6px;">
            🏆 {top_model}
        </div>
        <div style="color: #CBD5E1; font-size: 0.95rem; margin-top: 8px;">
            Algorithm: <strong>{mcdm_method}</strong> &nbsp;·&nbsp;
            Calculated Score: <strong style="color: #38BDF8;">{scores.iloc[0]:.1f} / 100</strong> &nbsp;·&nbsp;
            Victory Margin: <strong>+{delta:.1f} pts</strong> over {runner_up}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Stacked Contribution Chart
    st.markdown("### Weighted Criteria Contribution Breakdown")
    st.caption("Decomposes exactly how many points each criterion added to each model's final score:")
    contributions = norm_matrix.mul(normalized_weights, axis=1)
    ordered_models = scores.index.tolist()[::-1]
    
    fig_contrib = go.Figure()
    for idx, metric in enumerate(sel_metrics):
        fig_contrib.add_trace(go.Bar(
            y=ordered_models,
            x=contributions.loc[ordered_models, metric],
            name=metric,
            orientation="h",
            marker_color=COLORWAY[idx % len(COLORWAY)]
        ))
    fig_contrib.update_layout(
        barmode="stack",
        title="Weighted Points Contribution per Criterion",
        xaxis_title="Weighted Points (Sum = Total Score)",
        yaxis_title="Models"
    )
    st.plotly_chart(apply_plotly_theme(fig_contrib, max(340, 50 * len(sel_models))), use_container_width=True)
    
    # Full Decision Matrix
    rec_table = pd.DataFrame({
        "Final Score": scores,
        "Rank": np.arange(1, len(scores) + 1)
    }).join(df.loc[sel_models, sel_metrics])
    
    st.markdown("### Comprehensive Recommendation Decision Matrix")
    st.dataframe(rec_table.style.format({"Final Score": "{:.2f}"}), use_container_width=True)
    
    # Action Toolbar
    st.divider()
    a1, a2, a3, _ = st.columns([1.2, 1.2, 1.2, 2.5])
    if a1.button("💾 Save Recommendation", use_container_width=True):
        log_history(
            meta["id"],
            "recommendation",
            {"task": custom_task_name, "method": mcdm_method, "weights": weights, "models": sel_models},
            scores.round(2).to_dict()
        )
        st.toast("✅ Recommendation saved to analysis history!")
        
    a2.download_button(
        "⬇ Export Results CSV",
        rec_table.to_csv().encode("utf-8"),
        "llm_recommendations.csv",
        "text/csv",
        use_container_width=True
    )
    
    weights_summary_df = pd.DataFrame({
        "Criterion": sel_metrics,
        "Raw Weight": [weights[m] for m in sel_metrics],
        "Normalized Weight %": (normalized_weights * 100).round(1).values
    })
    
    rec_html = generate_html_report(
        meta["name"],
        f"Recommendation Analysis: {custom_task_name}",
        [
            ("Decision Weights Allocated", weights_summary_df),
            ("Final Recommendations & Rankings", rec_table),
            ("Contribution Breakdown Chart", fig_contrib)
        ]
    )
    a3.download_button(
        "⬇ Export HTML Report",
        rec_html.encode("utf-8"),
        "llm_recommendation_report.html",
        "text/html",
        use_container_width=True
    )


# ----------------------------------------------------------------- PAGE 5: Dataset Explorer
def render_explorer_page(meta: dict, df: pd.DataFrame):
    st.markdown(f"""
    <div class="hero-container">
        <h1 class="hero-title">🔍 Dataset Explorer & Statistical Profiler</h1>
        <div class="hero-caption">
            Explore raw values, query specific models, filter performance ranges, and inspect distribution histograms for <span class="badge-pill badge-blue">{meta['name']}</span>.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Search and Filter Toolbar
    f_col1, f_col2, f_col3 = st.columns([1.5, 1, 1])
    search_query = f_col1.text_input("🔎 Search Model Name", placeholder="e.g. Claude, GPT, Llama...")
    filter_metric = f_col2.selectbox("Filter Criterion", df.columns.tolist())
    
    col_min, col_max = float(df[filter_metric].min()), float(df[filter_metric].max())
    range_val = f_col3.slider(
        f"Filter Range for {filter_metric}",
        min_value=col_min,
        max_value=col_max,
        value=(col_min, col_max)
    )
    
    # Filter dataset
    filtered = df.copy()
    if search_query.strip():
        filtered = filtered[filtered.index.str.contains(search_query.strip(), case=False, regex=True)]
    filtered = filtered[(filtered[filter_metric] >= range_val[0]) & (filtered[filter_metric] <= range_val[1])]
    
    st.markdown(f"**Showing {len(filtered)} of {len(df)} Models**")
    st.dataframe(filtered, use_container_width=True)
    
    st.write("")
    st.markdown("### 📊 Distribution Deep-Dive for Selected Criterion")
    c_hist, c_box = st.columns(2)
    with c_hist:
        fig_hist = px.histogram(
            df,
            x=filter_metric,
            nbins=15,
            marginal="rug",
            title=f"Histogram & Density: {filter_metric}",
            color_discrete_sequence=["#3B82F6"]
        )
        st.plotly_chart(apply_plotly_theme(fig_hist, 360), use_container_width=True)
        
    with c_box:
        fig_violin = px.violin(
            df,
            y=filter_metric,
            box=True,
            points="all",
            title=f"Distribution Dispersion & Outliers: {filter_metric}",
            color_discrete_sequence=["#8B5CF6"]
        )
        st.plotly_chart(apply_plotly_theme(fig_violin, 360), use_container_width=True)
        
    # Statistical Quantile Profile
    st.markdown("### Criterion Percentiles & Spread")
    quantiles = pd.DataFrame({
        "Statistic": ["Min (0%)", "25th Percentile (Q1)", "Median (50%)", "75th Percentile (Q3)", "Max (100%)", "Standard Deviation", "Skewness"],
        "Value": [
            df[filter_metric].min(),
            df[filter_metric].quantile(0.25),
            df[filter_metric].median(),
            df[filter_metric].quantile(0.75),
            df[filter_metric].max(),
            df[filter_metric].std(),
            df[filter_metric].skew()
        ]
    })
    st.dataframe(quantiles.style.format({"Value": "{:.2f}"}), use_container_width=True)


# ----------------------------------------------------------------- PAGE 6: Datasets & History Library
def render_manage_page():
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">🗄️ Dataset Repository & Analysis History</h1>
        <div class="hero-caption">
            Manage your personal benchmark datasets, inspect past comparison runs, and export analytical records.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with get_db() as conn:
        datasets_df = pd.read_sql(
            "SELECT id, name, n_models AS models, n_criteria AS criteria, created_at, path FROM datasets WHERE username = ? ORDER BY id DESC",
            conn,
            params=(st.session_state.user,)
        )
        history_df = pd.read_sql(
            """SELECT h.id, h.kind, d.name AS dataset_name, h.params, h.result, h.created_at
               FROM analysis_history h
               LEFT JOIN datasets d ON d.id = h.dataset_id
               WHERE h.username = ? ORDER BY h.id DESC""",
            conn,
            params=(st.session_state.user,)
        )

    st.subheader("📦 Your Registered Benchmark Datasets")
    if datasets_df.empty:
        st.info("No datasets registered yet. Visit 'Upload dataset' or load the sample benchmark data.")
    else:
        for _, row in datasets_df.iterrows():
            with st.expander(f"📁 {row['name']} — {row['models']} models × {row['criteria']} criteria · Added {row['created_at']}"):
                if os.path.exists(row["path"]):
                    dataset_preview = pd.read_parquet(row["path"])
                    st.dataframe(dataset_preview.head(10), use_container_width=True)
                    
                    c_dl, c_del, _ = st.columns([1, 1, 4])
                    c_dl.download_button(
                        "⬇ Export CSV",
                        dataset_preview.to_csv(index=False).encode("utf-8"),
                        f"{row['name']}.csv",
                        key=f"dl_{row['id']}"
                    )
                    if c_del.button("🗑 Delete Dataset", key=f"del_{row['id']}"):
                        with get_db() as conn:
                            conn.execute("DELETE FROM datasets WHERE id = ?", (int(row["id"]),))
                            conn.execute("DELETE FROM analysis_history WHERE dataset_id = ?", (int(row["id"]),))
                        if os.path.exists(row["path"]):
                            os.remove(row["path"])
                        st.success(f"Deleted dataset '{row['name']}'.")
                        st.rerun()
                else:
                    st.warning("Underlying data file was not found on disk.")

    st.write("")
    st.subheader("📜 Saved Analysis & Recommendation History")
    if history_df.empty:
        st.info("No saved analysis snapshots yet. Use 'Save Snapshot' on the Compare or Recommendation pages.")
    else:
        for _, row in history_df.iterrows():
            with st.expander(f"Snapshot #{row['id']} · {row['kind'].title()} · Dataset: {row['dataset_name']} · {row['created_at']}"):
                st.markdown("**Configuration Parameters:**")
                st.json(json.loads(row["params"]))
                st.markdown("**Computed Result Rankings:**")
                res_series = pd.Series(json.loads(row["result"]), name="Score").sort_values(ascending=False)
                st.dataframe(res_series.to_frame(), use_container_width=True)
                st.download_button(
                    "⬇ Export Result CSV",
                    res_series.to_csv().encode("utf-8"),
                    f"history_snapshot_{row['id']}.csv",
                    key=f"hist_dl_{row['id']}"
                )


# ----------------------------------------------------------------- Authentication Page
def render_auth_page():
    st.markdown("""
    <div style="text-align: center; margin-top: 2.5rem; margin-bottom: 2rem;">
        <div style="font-size: 2.5rem; font-weight: 800; background: linear-gradient(135deg, #60A5FA 0%, #A78BFA 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            APEX LLM ANALYTICS
        </div>
        <p style="color: #94A3B8; font-size: 1.05rem; max-width: 650px; margin: 8px auto 0 auto; line-height: 1.5;">
            Enterprise Multi-Criteria LLM Performance Analysis & Recommendation System.<br>
            Benchmark, compare, and recommend frontier AI models strictly from empirical evaluation datasets.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    _, col_form, _ = st.columns([1, 1.25, 1])
    with col_form:
        st.markdown('<div class="bento-card" style="padding: 26px 32px; border: 1px solid rgba(255,255,255,0.12);">', unsafe_allow_html=True)
        tab_login, tab_register = st.tabs(["🔐 Sign In", "📝 Create Account"])
        
        with tab_login:
            st.write("")
            login_user = st.text_input("Username", key="login_username", placeholder="Enter your username")
            login_pass = st.text_input("Password", type="password", key="login_password", placeholder="••••••••")
            st.write("")
            if st.button("Sign In to Workspace", type="primary", use_container_width=True):
                if verify_login(login_user, login_pass):
                    st.session_state.user = login_user.strip()
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
                    
        with tab_register:
            st.write("")
            reg_user = st.text_input("Choose Username", key="reg_username", placeholder="e.g. kishore")
            reg_pass = st.text_input("Choose Password", type="password", key="reg_password", placeholder="At least 6 characters")
            reg_pass2 = st.text_input("Confirm Password", type="password", key="reg_password_confirm", placeholder="Repeat password")
            st.write("")
            if st.button("Register Workspace Account", type="primary", use_container_width=True):
                if reg_pass != reg_pass2:
                    st.error("Passwords do not match.")
                else:
                    error = register_user(reg_user, reg_pass)
                    if error:
                        st.error(error)
                    else:
                        st.success("Account created successfully! You can now sign in.")
                        
        st.markdown('</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- Main Application Controller
def main():
    init_database()
    
    if "user" not in st.session_state:
        render_auth_page()
        return

    # Fetch user datasets
    with get_db() as conn:
        user_datasets = pd.read_sql(
            "SELECT id, name, lower_is_better, path FROM datasets WHERE username = ? ORDER BY id DESC",
            conn,
            params=(st.session_state.user,)
        )

    # Sidebar Header
    st.sidebar.markdown(f"""
    <div class="sidebar-brand-box">
        <div class="brand-title">⚡ APEX ANALYTICS</div>
        <div class="brand-subtitle">Multi-Criteria LLM Intelligence</div>
    </div>
    <div class="user-profile-badge">
        <div class="user-avatar">{st.session_state.user[0].upper()}</div>
        <div>
            <div class="user-meta-name">{st.session_state.user}</div>
            <div class="user-meta-role">Workspace User • Pro</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Active Dataset Selector
    active_meta = None
    active_df = None

    if not user_datasets.empty:
        dataset_lookup = dict(zip(user_datasets.id, user_datasets.name))
        selected_id = st.sidebar.selectbox(
            "Active Benchmark Dataset",
            user_datasets.id.tolist(),
            format_func=lambda i: dataset_lookup[i]
        )
        row = user_datasets[user_datasets.id == selected_id].iloc[0]
        if os.path.exists(row.path):
            active_df = pd.read_parquet(row.path).set_index("model")
            active_meta = {
                "id": int(selected_id),
                "name": row["name"],
                "lower": json.loads(row.lower_is_better)
            }
            st.sidebar.markdown(f"""
            <div class="sidebar-dataset-box">
                <div style="font-size: 0.75rem; font-weight: 700; color: #38BDF8;">ACTIVE REPOSITORY</div>
                <div style="font-size: 0.82rem; color: #E2E8F0; margin-top: 2px;">{row['name']}</div>
                <div style="font-size: 0.72rem; color: #94A3B8; margin-top: 2px;">
                    {len(active_df)} Models &nbsp;·&nbsp; {active_df.shape[1]} Criteria
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.sidebar.error("Selected dataset file was missing.")
    else:
        st.sidebar.info("💡 No datasets in workspace. Visit 'Upload dataset' to get started.")

    st.sidebar.markdown("**NAVIGATION**")
    page = st.sidebar.radio(
        "Navigation Menu",
        [
            "Overview", 
            "Upload dataset", 
            "Compare models", 
            "Recommendation", 
            "Dataset Explorer", 
            "Datasets & history"
        ],
        label_visibility="collapsed"
    )

    st.sidebar.write("")
    if st.sidebar.button("🚪 Sign Out", use_container_width=True):
        del st.session_state["user"]
        st.rerun()

    # Routing
    if page == "Upload dataset":
        render_upload_page()
    elif page == "Datasets & history":
        render_manage_page()
    elif active_df is None:
        # Prompt user to load/upload dataset
        st.markdown(f"""
        <div class="hero-container">
            <h1 class="hero-title">👋 Welcome to APEX, {st.session_state.user}!</h1>
            <div class="hero-caption">
                Your analytics workspace is initialized. To start comparing and recommending models, upload your benchmark dataset or load our pre-packaged benchmark sample.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        c_u1, c_u2 = st.columns(2)
        with c_u1:
            st.markdown("""
            <div class="bento-card" style="min-height: 220px;">
                <h3 style="margin-top: 0; color: #60A5FA;">📁 Option 1: Upload Your Custom Dataset</h3>
                <p style="color: #94A3B8; font-size: 0.88rem; line-height: 1.5;">
                    Upload custom CSV, Parquet, or Excel files containing LLM evaluations (e.g. MMLU, GSM8K, HumanEval, Latency, Cost).
                </p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Go to Dataset Ingestion Studio", type="primary", use_container_width=True):
                st.session_state["page_override"] = "Upload dataset"
                st.rerun()
                
        with c_u2:
            st.markdown("""
            <div class="bento-card" style="min-height: 220px;">
                <h3 style="margin-top: 0; color: #10B981;">⚡ Option 2: Quick Start with Sample Benchmark</h3>
                <p style="color: #94A3B8; font-size: 0.88rem; line-height: 1.5;">
                    Instantly load real benchmark data from the OpenLLM Leaderboard v2 covering 12 flagship models across 8 critical benchmarks.
                </p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("🚀 Load OpenLLM v2 Dataset Now", type="secondary", use_container_width=True):
                sample_path = os.path.join(SAMPLE_DIR, "llm_benchmarks_wide.csv")
                if os.path.exists(sample_path):
                    sample_df = pd.read_csv(sample_path)
                    lower_cols = ["Latency_ms", "Cost_per_1M_Tokens"]
                    num_cols = ["MMLU_Pro", "GSM8K", "MATH_Benchmark", "HumanEval", "GPQA", "IFEval", "Latency_ms", "Cost_per_1M_Tokens"]
                    wide = sample_df.set_index("model")[num_cols]
                    save_path = os.path.join(DATA_DIR, f"{st.session_state.user}_sample_openllm.parquet")
                    wide.reset_index().to_parquet(save_path, index=False)
                    with get_db() as conn:
                        conn.execute(
                            "INSERT INTO datasets (username, name, path, n_models, n_criteria, lower_is_better, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (st.session_state.user, "Sample OpenLLM Benchmarks", save_path, wide.shape[0], wide.shape[1], json.dumps(lower_cols), dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                        )
                    st.success("Sample dataset loaded! Activating workspace...")
                    st.rerun()
    elif page == "Overview":
        render_overview_page(active_meta, active_df)
    elif page == "Compare models":
        render_compare_page(active_meta, active_df)
    elif page == "Recommendation":
        render_recommend_page(active_meta, active_df)
    elif page == "Dataset Explorer":
        render_explorer_page(active_meta, active_df)


if __name__ == "__main__":
    main()
