# Multi-Criteria LLM Performance Analysis and Recommendation System
### Data Science and Visualization (DSV) Project

A dataset-driven web application for benchmarking, comparing, and recommending Large Language Models (LLMs) based on user-uploaded evaluation datasets.

---

## 🚀 Key Features

1. **User Authentication & Personal Workspace**
   - Secure account registration and login with PBKDF2-HMAC-SHA256 password hashing.
   - Dedicated workspace per user: each user manages their own datasets, analyses, and recommendation runs.

2. **Dynamic Dataset Ingestion & Validation (CSV, Parquet, Excel)**
   - Supports **Wide Format** (one row per model, one column per benchmark/metric).
   - Supports **Long Format** (one row per model × benchmark evaluation, pivoted dynamically).
   - Automated column inspection: missing value analysis, duplicate row detection, data types.
   - Flexible missing value strategies: median imputation, mean imputation, zero fill, or complete case analysis.
   - Intelligent auto-detection of inverted metrics where *lower is better* (e.g., Latency, Cost, Perplexity, Error Rate).

3. **Multi-Dimensional Model Comparison & Visualizations**
   - **Interactive Radar Chart**: Compare multi-axial profiles across normalized (0–100) or raw scores.
   - **Grouped Bar Charts**: Side-by-side metric comparison or grouped by model.
   - **Performance Heatmap**: High-contrast matrix with normalized cell color scales and actual raw score labels.
   - **Leaderboard & Category Champions**: Identifies composite top performers and best-in-class models for every individual metric.
   - **Statistical Distributions**: Descriptive statistics (Mean, Median, Std, IQR, Range), score dispersion boxplots, and inter-metric correlation matrix.
   - **Trade-off & Pareto Frontier Analysis**: Discovers dominant models along the efficiency-versus-accuracy frontier (e.g., Benchmark Accuracy vs. Latency or Cost).

4. **Multi-Criteria Recommendation Engine (MCDM)**
   - Dual decision algorithms:
     - **Weighted Sum Model (WSM)**: Linear normalized multi-criteria weighting.
     - **TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)**: Measures relative closeness to the positive-ideal and negative-ideal solutions.
   - Pre-configured task presets (*Software Engineering*, *Customer Support Chatbot*, *Scientific Research*, *High-Throughput Production*) or custom objectives.
   - Interactive sliders (0–10) with automatic weight normalization.
   - Stacked horizontal contribution chart illustrating how much each benchmark contributed to the winning model's score.

5. **Reporting & Historical Analysis**
   - Save comparison snapshots and recommendation runs to SQLite database.
   - Export comparison tables and recommendations as CSV.
   - Export self-contained, interactive HTML reports with embedded Plotly charts.

---

## 📁 Dataset Format Specifications

### Wide Format Example (`llm_benchmarks_wide.csv`)
| model | MMLU_Pro | GSM8K | MATH_Benchmark | HumanEval | GPQA | IFEval | Latency_ms | Cost_per_1M_Tokens |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Claude 3.5 Sonnet | 78.2 | 96.4 | 78.3 | 92.0 | 65.0 | 88.0 | 42.5 | 9.00 |
| GPT-4o | 72.6 | 95.8 | 76.6 | 90.2 | 53.6 | 84.3 | 38.2 | 7.50 |
| Qwen2.5-72B | 71.6 | 95.6 | 83.1 | 86.4 | 49.2 | 84.1 | 35.0 | 1.20 |

### Long Format Example (`llm_benchmarks_long.csv`)
| model | benchmark | category | score | provider |
| :--- | :--- | :--- | :--- | :--- |
| Claude 3.5 Sonnet | HumanEval | Coding | 92.0 | Anthropic |
| Claude 3.5 Sonnet | GSM8K | Math | 96.4 | Anthropic |
| GPT-4o | HumanEval | Coding | 90.2 | OpenAI |

---

## 🏃 How to Run the Application

### Option 1: Double-click
Double-click `run.bat` in this folder.

### Option 2: PowerShell / Terminal
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

## 🌐 Public Demo (Streamlit Community Cloud)

1. Push this project to a **public GitHub repository**. Include `app.py`,
   `requirements.txt`, `.streamlit/config.toml`, and `sample_data/`.
2. Do not commit `dsv_llm_analytics.db`, `user_data/`, `.venv/`, or any
   uploaded datasets. These local files are excluded by `.gitignore`.
3. In [Streamlit Community Cloud](https://share.streamlit.io/), select **Create
   app**, choose the GitHub repository and branch, and set the main file to
   `app.py`.
4. Deploy the app. Visitors can create accounts and try the app using the
   included sample benchmarks.

**Demo limitations:** The app stores accounts, uploaded datasets, and analysis
history in a local SQLite database and local files. Streamlit Community Cloud
does not provide durable storage for these files, so they may be lost when the
app restarts or redeploys. Use sample data for a demo; do not use this setup for
important or sensitive data or as a production account system.

## 🖥️ Static Web Preview (GitHub Pages)

The [static preview](https://walkman2006.github.io/LLM-Benchmark/) provides a
clickable sample-data leaderboard. GitHub Pages cannot run the Python app, so
uploads, recommendations, accounts, and saved history are available only when
the Streamlit app is running on a Python hosting service.

