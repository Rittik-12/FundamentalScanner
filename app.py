from __future__ import annotations

import json
import os
import hmac
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.gemini_service import (
    analyse_news,
    company_brief,
    generate_competitors,
    peer_comparison_commentary,
)
from src.market_data import fetch_company_data, market_snapshot, search_tickers
from src.news import fetch_company_news
from src.ratios import (
    RATIO_DEFINITIONS,
    calculate_historical_ratios,
    calculate_valuation_ratios,
    latest_ratio_record,
    ratio_metadata,
)

load_dotenv(override=False)

st.set_page_config(
    page_title="EquityLens | Investor Research Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load Streamlit Community Cloud secrets into server-side environment variables.
# This also works with a local .streamlit/secrets.toml file. Do not prefill secret
# values into password widgets: that would send the secret back to each viewer's browser.
for _secret_name in ("GEMINI_API_KEY", "GEMINI_MODEL", "APP_ACCESS_PASSWORD", "X_BEARER_TOKEN"):
    try:
        _secret_value = st.secrets.get(_secret_name)
        if _secret_value and not os.getenv(_secret_name):
            os.environ[_secret_name] = str(_secret_value)
    except Exception:
        # No local secrets file is normal when developing without hosted secrets.
        pass

# Optional password gate. The Colab launcher or hosted secrets can set this.
_expected_access_password = os.getenv("APP_ACCESS_PASSWORD", "").strip()
if _expected_access_password and not st.session_state.get("dashboard_authenticated", False):
    st.markdown("## EquityLens dashboard access")
    st.caption("Enter the access password configured when this dashboard was launched.")
    with st.form("dashboard_access_form"):
        _entered_access_password = st.text_input("Access password", type="password")
        _login_submitted = st.form_submit_button("Unlock dashboard", type="primary")
    if _login_submitted:
        if hmac.compare_digest(_entered_access_password, _expected_access_password):
            st.session_state["dashboard_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect access password.")
    st.stop()

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}
      .hero {padding: 1.2rem 1.4rem; border-radius: 16px; background: linear-gradient(120deg,#101c35,#1e4260); color: #fff; margin-bottom: 1.2rem;}
      .hero h1 {margin: 0; font-size: 2rem; color: #fff;}
      .hero p {margin: .3rem 0 0 0; color: #d9e7f5;}
      .small-muted {font-size: .82rem; color: #728096;}
      div[data-testid="stMetric"] {background: rgba(120,140,160,.08); border: 1px solid rgba(120,140,160,.18); padding: 12px 14px; border-radius: 12px;}
      a {text-decoration: none;}
    </style>
    <div class="hero">
      <h1>EquityLens</h1>
      <p>Fundamental research • Financial ratios • News intelligence • Peer benchmarking</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_search(query: str):
    return search_tickers(query, max_results=12)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_company_data(symbol: str):
    return fetch_company_data(symbol)


@st.cache_data(ttl=900, show_spinner=False)
def cached_news(symbol: str, name: str, days: int, x_token_is_configured: bool):
    # The boolean is part of the cache key so adding an X token refreshes the feed.
    return fetch_company_news(symbol, name, limit=30, days=days, include_x=x_token_is_configured)


def _safe_float(value: Any) -> float | None:
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except (TypeError, ValueError):
        pass
    return None


def _format_ratio(metric: str, value: Any) -> str:
    value = _safe_float(value)
    if value is None:
        return "N/A"
    if metric in {
        "Gross profit margin", "Operating margin", "EBITDA margin", "Net profit margin",
        "Return on assets (ROA)", "Return on equity (ROE)", "Return on invested capital (ROIC)",
        "Free cash flow margin", "Debt-to-assets", "Equity ratio", "Free cash flow yield",
        "Earnings yield", "Dividend yield", "Dividend payout ratio", "Capex / Revenue",
        "Revenue growth", "Operating income growth", "Net income growth", "Free cash flow growth",
    }:
        return f"{value:.1%}"
    if metric.startswith("Days ") or metric == "Cash conversion cycle (CCC)":
        return f"{value:,.1f} days"
    if metric in {"Price / earnings (P/E)", "PEG ratio", "Forward P/E", "Price / book (P/B)", "Price / sales (P/S)", "EV / EBITDA", "EV / Sales", "EV / FCF", "Price / operating cash flow", "Debt-to-equity", "Net debt / EBITDA"}:
        return f"{value:,.2f}x"
    return f"{value:,.2f}"


def _prepare_ratio_table(latest: dict[str, Any], period: str) -> pd.DataFrame:
    rows = []
    metadata = ratio_metadata()
    for metric, meta in metadata.items():
        value = latest.get(metric)
        rows.append({
            "Pillar": meta["pillar"],
            "Ratio": metric,
            "Latest value": _format_ratio(metric, value),
            "Period": "Market snapshot" if meta["pillar"] == "Valuation" else period,
            "Formula": meta["formula"],
            "Investor interpretation": meta["interpretation"],
        })
    return pd.DataFrame(rows)


def _build_peer_row(company: dict[str, Any]) -> dict[str, Any]:
    history = calculate_historical_ratios(
        company.get("income"), company.get("balance"), company.get("cashflow"), company.get("info") or {}
    )
    valuation = calculate_valuation_ratios(company.get("info") or {}, history.iloc[0] if not history.empty else None)
    latest = latest_ratio_record(history, valuation)
    row = {
        "Company": company.get("name") or company.get("symbol"),
        "Ticker": company.get("symbol"),
        "Sector": company.get("sector") or "",
        "Industry": company.get("industry") or "",
        "Period": latest.get("Period", "N/A"),
    }
    for metric in RATIO_DEFINITIONS:
        row[metric] = _safe_float(latest.get(metric))
    return row


def _json_safe(obj: Any):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj) if not isinstance(obj, (dict, list, tuple)) else False:
        return None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _fetch_peer(symbol: str):
    company = cached_company_data(symbol)
    row = _build_peer_row(company)
    if not any(row.get(metric) is not None for metric in ["Net profit margin", "Current ratio", "Debt-to-equity", "Asset turnover"]):
        raise ValueError("Financial statements returned too few usable ratios.")
    return row


def _run_research(symbol: str, gemini_key: str, gemini_model: str, days: int, manual_peers: list[str]):
    company = cached_company_data(symbol)
    history = calculate_historical_ratios(
        company.get("income"), company.get("balance"), company.get("cashflow"), company.get("info") or {}
    )
    valuation = calculate_valuation_ratios(company.get("info") or {}, history.iloc[0] if not history.empty else None)
    latest = latest_ratio_record(history, valuation)
    period = str(latest.get("Period", "Not available"))

    brief = company_brief(company, api_key=gemini_key, model=gemini_model)
    articles = cached_news(symbol, company.get("name") or symbol, days, bool(os.getenv("X_BEARER_TOKEN", "").strip()))
    news_analysis = analyse_news(company.get("name") or symbol, symbol, articles, api_key=gemini_key, model=gemini_model)

    competitor_error = None
    try:
        competitor_suggestions = generate_competitors(company, api_key=gemini_key, model=gemini_model, limit=10)
    except Exception as exc:
        competitor_suggestions = []
        competitor_error = str(exc)

    # Explicit user-provided symbols are appended and take precedence over duplicate AI suggestions.
    candidates = []
    seen = {symbol.upper()}
    for peer_symbol in manual_peers:
        peer_symbol = peer_symbol.strip().upper()
        if peer_symbol and peer_symbol not in seen:
            candidates.append({"name": peer_symbol, "ticker": peer_symbol, "exchange": "User supplied", "reason": "Manually added by user"})
            seen.add(peer_symbol)
    for item in competitor_suggestions:
        peer_symbol = item.get("ticker", "").upper().strip()
        if peer_symbol and peer_symbol not in seen and len(candidates) < 10:
            candidates.append(item)
            seen.add(peer_symbol)

    peer_rows, peer_errors = [], []
    if candidates:
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_candidate = {
                executor.submit(_fetch_peer, item["ticker"]): item for item in candidates[:10]
            }
            for future in as_completed(future_to_candidate):
                candidate = future_to_candidate[future]
                try:
                    row = future.result()
                    row["AI suggested name"] = candidate.get("name", "")
                    row["Why considered a peer"] = candidate.get("reason", "")
                    peer_rows.append(row)
                except Exception as exc:
                    peer_errors.append({"ticker": candidate.get("ticker"), "name": candidate.get("name"), "error": str(exc)})

    # Put the target firm first, followed by peers, for every peer-ratio view.
    target_row = _build_peer_row(company)
    comparison_rows = [target_row] + sorted(peer_rows, key=lambda row: row.get("Company", ""))
    comparison_payload = {
        "target_company": target_row,
        "peer_companies": peer_rows,
        "metric_definitions": {k: {"pillar": v[0], "formula": v[1]} for k, v in RATIO_DEFINITIONS.items()},
    }
    commentary = peer_comparison_commentary(company.get("name") or symbol, _json_safe(comparison_payload), api_key=gemini_key, model=gemini_model)

    return {
        "company": company,
        "history": history,
        "valuation": valuation,
        "latest": latest,
        "period": period,
        "brief": brief,
        "articles": articles,
        "news_analysis": news_analysis,
        "competitor_suggestions": competitor_suggestions,
        "competitor_error": competitor_error,
        "peer_rows": peer_rows,
        "peer_errors": peer_errors,
        "comparison_rows": comparison_rows,
        "commentary": commentary,
        "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }


# ----------------------------- Sidebar controls -----------------------------
with st.sidebar:
    if _expected_access_password and st.button("Log out", use_container_width=True):
        st.session_state["dashboard_authenticated"] = False
        st.rerun()
    st.header("Research inputs")
    _gemini_key_input = st.text_input(
        "Gemini API key (optional override)",
        value="",
        type="password",
        help="A key configured in Streamlit Secrets is used automatically. Enter a key here only to override it for this session.",
    )
    if _gemini_key_input.strip():
        os.environ["GEMINI_API_KEY"] = _gemini_key_input.strip()
    gemini_key = _gemini_key_input.strip() or os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", "gemini-flash-latest"))
    _x_token_input = st.text_input(
        "X API bearer token (optional override)",
        value="",
        type="password",
        help="A token configured in Streamlit Secrets is used automatically. X recent-search access depends on your X developer plan.",
    )
    if _x_token_input.strip():
        os.environ["X_BEARER_TOKEN"] = _x_token_input.strip()
    x_token = _x_token_input.strip() or os.getenv("X_BEARER_TOKEN", "").strip()
    st.divider()
    st.caption("News lookback")
    news_days = st.select_slider("Look back (days)", options=[7, 14, 30, 60, 90], value=30)
    st.caption("Peer symbols")
    manual_peer_text = st.text_area(
        "Optional: add or override peer tickers",
        placeholder="Example: MSFT, ORCL, SAP",
        height=80,
        help="These are added before Gemini's peer suggestions. Enter Yahoo Finance symbols, separated by commas.",
    )
    st.caption("Data source: Yahoo Finance via yfinance; qualitative analysis: Gemini.")

if not gemini_key.strip():
    st.warning("Add your Gemini API key in the sidebar to enable the company brief, competitor discovery and AI news/peer analysis. Financial ratios and raw news retrieval can still run without it.")

# ----------------------------- Search workflow -----------------------------
st.subheader("1. Find a listed company")
with st.form("company_search_form", clear_on_submit=False):
    query = st.text_input("Company name or Yahoo Finance ticker", placeholder="e.g. Infosys, Reliance Industries, AAPL, MSFT")
    search_submitted = st.form_submit_button("Search company", type="primary")

if search_submitted:
    st.session_state.pop("research_result", None)
    with st.spinner("Searching Yahoo Finance listings..."):
        try:
            matches = cached_search(query)
            st.session_state["ticker_matches"] = matches
            st.session_state["ticker_query"] = query
        except Exception as exc:
            st.error(f"Search failed: {exc}")

matches = st.session_state.get("ticker_matches", [])
if matches:
    labels = [f"{m['name']}  |  {m['symbol']}  |  {m.get('exchange', '')}" for m in matches]
    selected_label = st.selectbox("Select the correct listed company", labels, index=0)
    selected_index = labels.index(selected_label)
    selected_ticker = matches[selected_index]["symbol"]
    selected_meta = matches[selected_index]
    st.caption(f"Selected listing: {selected_meta.get('name')} · {selected_meta.get('type')} · {selected_meta.get('exchange')}")
    manual_peers = [p.strip().upper() for p in manual_peer_text.split(",") if p.strip()]
    run = st.button("Run full investor research", type="primary", use_container_width=True)
    if run:
        if not gemini_key.strip():
            st.warning("For the complete workflow, add a Gemini API key in the sidebar. You can still run the numeric and raw-news sections without Gemini, but company brief/competitors/AI summaries will be limited.")
        with st.spinner("Collecting financial statements, calculating ratios, reviewing news and benchmarking peers. This can take a few minutes..."):
            try:
                result = _run_research(selected_ticker, gemini_key.strip(), gemini_model.strip() or "gemini-flash-latest", news_days, manual_peers)
                st.session_state["research_result"] = result
                st.session_state["research_ticker"] = selected_ticker
            except Exception as exc:
                st.error(f"Could not complete the analysis for {selected_ticker}: {exc}")
                st.exception(exc)

result = st.session_state.get("research_result")
if result and matches:
    active_symbol = matches[selected_index]["symbol"]
    if result["company"].get("symbol") != active_symbol:
        result = None

if result:
    company = result["company"]
    name = company.get("name") or company.get("symbol")
    symbol = company.get("symbol")
    st.divider()
    st.markdown(f"## {name} <span class='small-muted'>({symbol})</span>", unsafe_allow_html=True)
    st.caption(f"{company.get('sector') or 'Sector not reported'} · {company.get('industry') or 'Industry not reported'} · {company.get('country') or ''} · Research generated {result['created_at']}")
    st.info("This dashboard is a screening and research aid, not personalised investment advice. Verify key figures against audited annual reports, exchange filings and company disclosures before investing.")

    tabs = st.tabs(["Company overview", "Financial ratios", "News intelligence", "Peer comparison", "Methodology & caveats"])

    # ----------------------------- Company overview -----------------------------
    with tabs[0]:
        st.subheader("What the company does")
        st.write(result["brief"])
        snapshot = market_snapshot(company)
        columns = st.columns(4)
        metrics = [
            ("Share price", snapshot.get("Price"), company.get("currency", "")),
            ("Market capitalisation", snapshot.get("Market cap"), company.get("currency", "")),
            ("52-week high", snapshot.get("52-week high"), company.get("currency", "")),
            ("52-week low", snapshot.get("52-week low"), company.get("currency", "")),
        ]
        for col, (label, value, currency) in zip(columns, metrics):
            if value is None:
                display = "N/A"
            elif label == "Market capitalisation":
                try:
                    n = float(value)
                    if abs(n) >= 1e12:
                        display = f"{currency} {n/1e12:,.2f}T"
                    elif abs(n) >= 1e9:
                        display = f"{currency} {n/1e9:,.2f}B"
                    elif abs(n) >= 1e7:
                        display = f"{currency} {n/1e7:,.2f}Cr"
                    else:
                        display = f"{currency} {n:,.2f}"
                except Exception:
                    display = str(value)
            else:
                display = f"{currency} {value:,.2f}" if isinstance(value, (int, float)) else str(value)
            col.metric(label, display)
        left, right = st.columns(2)
        with left:
            st.markdown("**Business information**")
            st.write(f"- **Website:** {company.get('website') or 'Not reported'}")
            st.write(f"- **Employees:** {company.get('employees') or 'Not reported'}")
            st.write(f"- **Exchange:** {company.get('exchange') or 'Not reported'}")
            st.write(f"- **Reporting currency:** {company.get('currency') or 'Not reported'}")
        with right:
            st.markdown("**Market snapshot**")
            snapshot_df = pd.DataFrame([{"Metric": k, "Value": str(v) if v is not None else "N/A"} for k, v in snapshot.items()])
            st.dataframe(snapshot_df, hide_index=True, use_container_width=True)
        if company.get("business_summary"):
            with st.expander("View original Yahoo Finance business description"):
                st.write(company["business_summary"])

    # ----------------------------- Financial ratios -----------------------------
    with tabs[1]:
        st.subheader("Five-pillar financial ratio analysis")
        st.caption("Annual ratios are calculated from reported statements. Valuation ratios are based on the latest available market quote and quote statistics, so their date may differ from the annual statement period.")
        latest_table = _prepare_ratio_table(result["latest"], result["period"])
        pillar_filter = st.multiselect("Filter pillars", ["Profitability", "Liquidity", "Solvency", "Efficiency", "Valuation"], default=["Profitability", "Liquidity", "Solvency", "Efficiency", "Valuation"])
        filtered = latest_table[latest_table["Pillar"].isin(pillar_filter)]
        st.dataframe(filtered, hide_index=True, use_container_width=True, height=650)
        st.download_button(
            "Download all latest ratios (CSV)",
            data=latest_table.to_csv(index=False).encode("utf-8"),
            file_name=f"{symbol}_latest_ratios.csv",
            mime="text/csv",
        )

        history = result["history"].copy()
        if not history.empty and len(history.columns) > 1:
            st.markdown("### Historical trend")
            annual_metrics = [c for c in history.columns if c != "Period"]
            chosen_metric = st.selectbox("Choose ratio to trend", annual_metrics, index=annual_metrics.index("Net profit margin") if "Net profit margin" in annual_metrics else 0)
            chart_df = history[["Period", chosen_metric]].copy()
            chart_df[chosen_metric] = pd.to_numeric(chart_df[chosen_metric], errors="coerce")
            chart_df = chart_df.dropna().sort_values("Period")
            if not chart_df.empty:
                fig = px.line(chart_df, x="Period", y=chosen_metric, markers=True, title=f"{chosen_metric} — annual trend")
                fig.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig, use_container_width=True)
            hist_display = history.copy()
            for col in annual_metrics:
                hist_display[col] = hist_display[col].apply(lambda x: _format_ratio(col, x))
            st.markdown("### Historical ratio table")
            st.dataframe(hist_display, hide_index=True, use_container_width=True)
            st.download_button(
                "Download historical financial ratios (CSV)",
                data=history.to_csv(index=False).encode("utf-8"),
                file_name=f"{symbol}_historical_ratios.csv",
                mime="text/csv",
            )
        else:
            st.warning("Historical annual statement data is limited. Check the exchange listing or refer to the company's annual reports.")

        st.markdown("### Quick interpretation guide")
        st.write("A ratio is a signal, not a standalone verdict. Compare trends across several years, peer distributions, business models, accounting policies and the economic cycle.")

    # ----------------------------- News intelligence -----------------------------
    with tabs[2]:
        st.subheader("Recent news and investor relevance")
        news_analysis = result["news_analysis"]
        tone = news_analysis.get("overall_tone", "Insufficient data")
        st.metric("Overall news tone (Gemini assessment)", tone)
        st.write(news_analysis.get("executive_summary", "No news summary available."))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Potential catalysts**")
            catalysts = news_analysis.get("potential_catalysts") or []
            if catalysts:
                for item in catalysts:
                    st.write(f"- {item}")
            else:
                st.caption("None identified from the retrieved sample.")
        with c2:
            st.markdown("**Risks to monitor**")
            risks = news_analysis.get("risks_to_monitor") or []
            if risks:
                for item in risks:
                    st.write(f"- {item}")
            else:
                st.caption("None identified from the retrieved sample.")

        article_assessments = {str(item.get("id")): item for item in news_analysis.get("items", []) if isinstance(item, dict)}
        articles = result.get("articles", [])
        st.markdown(f"### Retrieved articles and posts ({len(articles)})")
        if not articles:
            st.warning("No articles were returned. Try extending the lookback window or checking the company spelling/ticker.")
        for idx, article in enumerate(articles, 1):
            assessment = article_assessments.get(str(idx), {})
            headline = article.get("title", "Untitled")
            source = article.get("source", "Unknown source")
            date = article.get("published", "Date not provided")
            impact = assessment.get("impact", "Not assessed")
            sentiment = assessment.get("sentiment", "Not assessed")
            with st.expander(f"{idx}. {headline}  |  {impact} impact · {sentiment}"):
                st.caption(f"{source} · {date}")
                if article.get("summary"):
                    st.write(article["summary"])
                if assessment.get("why_it_matters"):
                    st.write(f"**Why it may matter:** {assessment['why_it_matters']}")
                st.markdown(f"[Open original source]({article.get('url')})")
        if articles:
            news_export = pd.DataFrame(articles)
            st.download_button("Download news feed (CSV)", news_export.to_csv(index=False).encode("utf-8"), f"{symbol}_news.csv", "text/csv")
        if not gemini_key.strip():
            st.caption("Add a Gemini API key to enable article-level impact and sentiment assessments. Raw source links are shown above.")
        st.caption("Coverage note: this is a public-web news sample, not an exhaustive archive. Social posts may be unavailable without eligible X API access.")

    # ----------------------------- Peer comparison -----------------------------
    with tabs[3]:
        st.subheader("Direct competitor benchmarking")
        suggestions = result.get("competitor_suggestions", [])
        if result.get("competitor_error"):
            st.warning(f"Gemini competitor discovery could not be completed: {result['competitor_error']}")
        if suggestions:
            st.markdown("**Gemini's suggested direct competitors**")
            suggestions_df = pd.DataFrame(suggestions)
            st.dataframe(suggestions_df, hide_index=True, use_container_width=True)
        else:
            st.info("No AI competitor suggestions are available. Add competitor ticker symbols in the sidebar and run the analysis again.")

        peer_rows = result.get("peer_rows", [])
        peer_errors = result.get("peer_errors", [])
        if peer_rows:
            st.markdown(f"### Verified peer financials ({len(peer_rows)} peers + target company)")
            st.caption("A peer is included in the ratio matrix only when Yahoo Finance returned usable annual statements. Ticker existence alone is not treated as financial validation.")
            comparison_df = pd.DataFrame(result["comparison_rows"])
            identity_cols = ["Company", "Ticker", "Sector", "Period"]
            ratio_cols = list(RATIO_DEFINITIONS.keys())
            all_cols = identity_cols + ratio_cols
            compare_pillar = st.selectbox("Compare pillar", ["All pillars", "Profitability", "Liquidity", "Solvency", "Efficiency", "Valuation"])
            if compare_pillar == "All pillars":
                selected_ratio_cols = ratio_cols
            else:
                selected_ratio_cols = [m for m, meta in RATIO_DEFINITIONS.items() if meta[0] == compare_pillar]
            view_cols = identity_cols + selected_ratio_cols
            display_df = comparison_df[[c for c in view_cols if c in comparison_df.columns]].copy()
            for metric in selected_ratio_cols:
                if metric in display_df.columns:
                    display_df[metric] = display_df[metric].apply(lambda x: _format_ratio(metric, x))
            st.dataframe(display_df, hide_index=True, use_container_width=True, height=540)
            st.download_button(
                "Download full peer ratio matrix (CSV)",
                data=comparison_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{symbol}_peer_comparison.csv",
                mime="text/csv",
            )
            st.markdown("### Peer comparison — selected indicators")
            chart_metrics = [m for m in ["Net profit margin", "Return on equity (ROE)", "Current ratio", "Debt-to-equity", "Asset turnover", "Price / earnings (P/E)"] if m in comparison_df.columns]
            chart_metric = st.selectbox("Metric to compare", chart_metrics)
            chart_data = comparison_df[["Company", chart_metric]].copy()
            chart_data[chart_metric] = pd.to_numeric(chart_data[chart_metric], errors="coerce")
            chart_data = chart_data.dropna()
            if not chart_data.empty:
                fig = px.bar(chart_data, x="Company", y=chart_metric, title=f"Peer comparison: {chart_metric}", text_auto=".2f")
                fig.update_layout(height=380, xaxis_tickangle=-25, margin=dict(l=10, r=10, t=50, b=80))
                st.plotly_chart(fig, use_container_width=True)
            st.markdown("### Gemini's peer interpretation")
            st.write(result.get("commentary", "No comparison commentary available."))
        else:
            st.warning("No competitor financial statements could be validated. Add Yahoo Finance ticker symbols in the sidebar, check exchange suffixes (for example, .NS for NSE India), and rerun.")
        if peer_errors:
            with st.expander(f"Peer tickers not included ({len(peer_errors)}) — see retrieval issues"):
                st.dataframe(pd.DataFrame(peer_errors), hide_index=True, use_container_width=True)

    # ----------------------------- Methodology -----------------------------
    with tabs[4]:
        st.subheader("Ratio definitions and calculation notes")
        metadata = ratio_metadata()
        definitions_df = pd.DataFrame([
            {"Pillar": meta["pillar"], "Ratio": metric, "Formula": meta["formula"], "What it indicates": meta["interpretation"]}
            for metric, meta in metadata.items()
        ])
        st.dataframe(definitions_df, hide_index=True, use_container_width=True, height=680)
        st.markdown("### Important limitations")
        limitations = [
            "**Five pillars:** Profitability, liquidity, solvency, efficiency and valuation. Some investment frameworks use different pillar groupings; valuation is included as the fifth pillar because it is essential to an investor's entry-price decision.",
            "**Source coverage:** yfinance is an open-source interface to Yahoo Finance's publicly available data. Coverage, refresh timing, statement labels and historical depth vary by company and exchange. It is not an official exchange feed.",
            "**Accounting differences:** Ratios can be distorted by one-off gains/losses, acquisitions, leases, exceptional items, different fiscal year ends, currency translation or changes in accounting policy.",
            "**Sector comparability:** Current/quick ratios and debt/equity can be less meaningful for banks, insurers, NBFCs, brokers, REITs and other financial businesses. Inventory/receivable/payable ratios are generally not meaningful for many service and financial firms.",
            "**Averages:** Where possible, turnover and return ratios use average opening/closing balance-sheet values. If the previous year is unavailable, the current closing balance is used, which can reduce comparability.",
            "**Cash conversion cycle:** Uses cost of revenue as a proxy for purchases in payable turnover and may not reflect supplier purchases exactly.",
            "**Valuation:** P/E, P/B, P/S and EV multiples use Yahoo quote fields where available. FCF yield / earnings yield may use statement or quote data with different reporting periods. Always check the as-of date and definitions.",
            "**Negative values:** Negative earnings, equity, EBITDA or working capital can make common multiples mathematically calculable but economically misleading. Interpret them with care.",
            "**News:** Yahoo Finance, Google News RSS and GDELT coverage is a retrieved sample. X integration is optional and depends on your API access. Gemini only sees headlines/snippets passed to it; it does not independently verify the underlying story.",
            "**AI-generated content:** Gemini's company descriptions, competitor suggestions and qualitative interpretations can contain errors. Competitor tickers are checked by attempting to retrieve statements, but strategic relevance still requires human review.",
            "**No investment recommendation:** This dashboard does not calculate intrinsic value, forecast cash flows or assess your risk tolerance. It is not a buy/sell signal or investment advice.",
        ]
        for item in limitations:
            st.markdown(f"- {item}")
        st.markdown("### Sources and verification")
        st.markdown("- [Yahoo Finance](https://finance.yahoo.com/) — quotes, company profile, statements and news.")
        st.markdown("- [yfinance documentation](https://ranaroussi.github.io/yfinance/) — Python interface documentation and usage limitations.")
        st.markdown("- [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/) — Gemini API client documentation.")
        st.markdown("- [GDELT Project](https://www.gdeltproject.org/) — public global news data.")

else:
    st.markdown("### How to use the dashboard")
    st.write("1. Add your Gemini API key in the sidebar. 2. Search for a company name or ticker. 3. Select the correct exchange listing. 4. Run the analysis. 5. Review ratios, news and peers, then export the tables as CSV.")
    st.write("For Indian listings, Yahoo Finance symbols often use `.NS` (NSE) or `.BO` (BSE), for example `RELIANCE.NS` or `TCS.NS`. Always confirm that the selected listing is the right share class and exchange.")
    st.info("Tip: You can enter up to 10 direct peer tickers in the sidebar to supplement or override Gemini's peer suggestions.")
