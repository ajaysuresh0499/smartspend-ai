import calendar
import html
import urllib.request
import xml.etree.ElementTree as ET
import ollama
import pandas as pd
import plotly.express as px
import streamlit as st

from categorizer import (
    CATEGORIES,
    ask_financial_qa,
    categorize_transactions,
    compute_money_wrapped,
    detect_recurring,
    generate_savings_insights,
)
from parser import auto_map_columns, load_raw_statement, normalize_dataframe

st.set_page_config(page_title="BagCheck 💸", page_icon="💸", layout="wide")

GREEN_PALETTE = ["#10b981", "#34d399", "#059669", "#14b8a6", "#6ee7b7", "#047857", "#2dd4bf", "#a7f3d0"]

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.4rem !important;
        padding-bottom: 1.5rem !important;
    }
    [data-testid="stSidebarContent"] {
        padding-top: 1rem !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #042f2e 0%, #021814 100%);
        border-right: 1px solid rgba(16, 185, 129, 0.2);
    }
    [data-testid="stSidebar"] hr {
        margin: 0.6rem 0 !important;
        border-color: rgba(16, 185, 129, 0.22) !important;
    }
    .brand-card {
        background: linear-gradient(135deg, #10b981 0%, #34d399 100%);
        padding: 14px 16px;
        border-radius: 14px;
        margin-bottom: 10px;
        box-shadow: 0 4px 18px rgba(16, 185, 129, 0.3);
    }
    .brand-card h2, .brand-card p {
        color: #022c22 !important;
        margin: 0;
    }
    .privacy-pill {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.55);
        color: #6ee7b7;
        border-radius: 999px;
        padding: 5px 10px;
        font-size: 0.78rem;
        text-align: center;
        margin-bottom: 12px;
    }
    .hero-banner {
        background: linear-gradient(120deg, rgba(16,185,129,0.18), rgba(5,150,105,0.12), rgba(20,184,166,0.15));
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 14px;
    }
    .kpi-card {
        border-radius: 14px;
        padding: 12px 16px;
        border: 1px solid rgba(16, 185, 129, 0.22);
        background: rgba(11, 31, 23, 0.85);
    }
    .kpi-spend { border-top: 3px solid #f43f5e; }
    .kpi-income { border-top: 3px solid #10b981; }
    .kpi-rate { border-top: 3px solid #34d399; }
    .kpi-save { border-top: 3px solid #fbbf24; }
    .kpi-label { font-size: 0.82rem; color: #a7f3d0; opacity: 0.85; margin-bottom: 2px; }
    .kpi-value { font-size: 1.65rem; font-weight: 700; line-height: 1.2; color: #ecfdf5; }
    .kpi-sub { font-size: 0.75rem; color: #6ee7b7; opacity: 0.75; margin-top: 3px; }
    .wrapped-strip {
        background: linear-gradient(90deg, rgba(16,185,129,0.16), rgba(20,184,166,0.10));
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 12px;
        padding: 10px 16px;
        margin: 10px 0 12px 0;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        font-size: 0.88rem;
    }
    .cal-grid {
        display: grid;
        grid-template-columns: repeat(7, 1fr);
        gap: 8px;
        margin-top: 8px;
    }
    .cal-hdr {
        text-align: center;
        font-size: 0.78rem;
        font-weight: 600;
        color: #6ee7b7;
        padding-bottom: 4px;
    }
    .cal-cell {
        border-radius: 10px;
        padding: 8px;
        min-height: 74px;
        border: 1px solid rgba(16, 185, 129, 0.18);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .cal-empty {
        background: transparent;
        border: 1px dashed rgba(148, 163, 184, 0.12);
    }
    .cal-day { font-size: 0.78rem; opacity: 0.75; font-weight: 600; }
    .cal-amt { font-size: 0.92rem; font-weight: 700; color: #ecfdf5; }
    .cal-cnt { font-size: 0.7rem; opacity: 0.7; }
    .ticker-wrap {
        width: 100%;
        overflow: hidden;
        background: #041c15;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 10px;
        padding: 7px 0;
        margin-bottom: 12px;
        white-space: nowrap;
    }
    .ticker-move {
        display: inline-block;
        padding-left: 100%;
        animation: ticker-scroll 100s linear infinite;
    }
    .ticker-wrap:hover .ticker-move {
        animation-play-state: paused;
    }
    .ticker-item {
        display: inline-block;
        margin-right: 48px;
        font-size: 0.86rem;
        color: #d1fae5;
    }
    .ticker-item a {
        color: #34d399;
        text-decoration: none;
        font-weight: 600;
    }
    .ticker-item a:hover {
        text-decoration: underline;
    }
    @keyframes ticker-scroll {
        0% { transform: translate3d(0, 0, 0); }
        100% { transform: translate3d(-100%, 0, 0); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_default_ollama_model() -> str:
    try:
        models = ollama.list()
        names = [m["model"] for m in models.get("models", [])]
        for n in names:
            if "llama3.2" in n:
                return n
        return names[0] if names else "llama3.2"
    except Exception:
        return "llama3.2"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_money_feeds(limit: int = 12) -> list[dict]:
    feeds = [
        ("Moneycontrol", "https://www.moneycontrol.com/rss/MCtopnews.xml"),
        ("ET Wealth", "https://economictimes.indiatimes.com/wealth/rssfeeds/837555174.cms"),
        ("LiveMint Money", "https://www.livemint.com/rss/money"),
    ]
    items = []
    for source, url in feeds:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                root = ET.fromstring(resp.read())
            for entry in root.findall(".//item")[:4]:
                title = (entry.findtext("title") or "").strip()
                link = (entry.findtext("link") or "").strip()
                if title and link:
                    items.append({"source": source, "title": title, "link": link})
        except Exception:
            continue
    return items[:limit]


def render_money_ticker():
    news = fetch_money_feeds()
    if not news:
        return

    ticker_spans = "".join(
        f'<span class="ticker-item">🟢 <b>{html.escape(n["source"])}:</b> '
        f'<a href="{html.escape(n["link"])}" target="_blank">{html.escape(n["title"])}</a></span>'
        for n in news
    )
    st.markdown(f'<div class="ticker-wrap"><div class="ticker-move">{ticker_spans}</div></div>', unsafe_allow_html=True)


def render_calendar_heatmap(exp_df: pd.DataFrame, currency: str):
    """Render a 7-column Mon-Sun calendar grid showing daily spend."""
    if exp_df.empty:
        st.info("No expenses in this period to show on the calendar.")
        return

    avail_months = sorted(exp_df["date"].dt.to_period("M").astype(str).unique(), reverse=True)
    cal_month = st.selectbox("Select Month", avail_months, index=0, key="cal_month_select")

    year, month = map(int, cal_month.split("-"))
    m_df = exp_df[exp_df["date"].dt.to_period("M").astype(str) == cal_month]

    daily_spend = m_df.groupby(m_df["date"].dt.day)["abs_amount"].sum().to_dict()
    daily_count = m_df.groupby(m_df["date"].dt.day)["abs_amount"].count().to_dict()
    max_day_spend = max(daily_spend.values()) if daily_spend else 1.0

    cal_weeks = calendar.monthcalendar(year, month)
    headers = "".join(f'<div class="cal-hdr">{d}</div>' for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

    cells = []
    for week in cal_weeks:
        for day in week:
            if day == 0:
                cells.append('<div class="cal-cell cal-empty"></div>')
            else:
                amt = daily_spend.get(day, 0.0)
                cnt = daily_count.get(day, 0)
                if amt == 0:
                    bg = "rgba(11, 31, 23, 0.45)"
                elif amt >= max_day_spend * 0.65:
                    bg = "rgba(244, 63, 94, 0.25)"
                elif amt >= max_day_spend * 0.25:
                    bg = "rgba(245, 158, 11, 0.22)"
                else:
                    bg = "rgba(16, 185, 129, 0.20)"

                amt_str = f"{currency}{amt:,.0f}" if amt > 0 else "—"
                cnt_str = f"{cnt} txn{'s' if cnt != 1 else ''}" if cnt > 0 else "No spend"
                cells.append(
                    f'<div class="cal-cell" style="background:{bg};">'
                    f'<div class="cal-day">{day}</div>'
                    f'<div class="cal-amt">{amt_str}</div>'
                    f'<div class="cal-cnt">{cnt_str}</div>'
                    f'</div>'
                )

    st.markdown(f'<div class="cal-grid">{headers}{"".join(cells)}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_load(file_name: str, file_bytes: bytes, password: str):
    return load_raw_statement(file_name, file_bytes, password=password or None)


def get_sample_statement_bytes() -> bytes:
    sample_csv = """Date,Narration,WithdrawalAmt.,DepositAmt.
2026-11-28,UPI-ZOMATO-FOOD-DELIVERY,640.00,
2026-11-27,NETFLIX ENTERTAINMENT INDIA,649.00,
2026-11-26,ZEPTO GROCERY DELIVERY,1120.00,
2026-11-25,BESCOM ELECTRICITY BANGALORE,2450.00,
2026-11-24,UBER TRIP BANGALORE,385.00,
2026-11-22,AMAZON INDIA RETAIL,3299.00,
2026-11-20,SPOTIFY INDIA SUBSCRIPTION,119.00,
2026-11-18,SWIGGY INSTAMART GROCERIES,890.00,
2026-11-15,HPCL PETROL PUMP,2000.00,
2026-11-10,AIRTEL FIBER BROADBAND,1179.00,
2026-11-05,RENT TRANSFER NOV 2026,22000.00,
2026-11-01,ACME TECH SALARY CREDIT,,125000.00
2026-10-27,NETFLIX ENTERTAINMENT INDIA,649.00,
2026-10-25,SWIGGY FOOD ORDER,720.00,
2026-10-20,SPOTIFY INDIA SUBSCRIPTION,119.00,
2026-10-15,ZEPTO GROCERY DELIVERY,1450.00,
2026-10-10,AIRTEL FIBER BROADBAND,1179.00,
2026-10-05,RENT TRANSFER OCT 2026,22000.00,
2026-10-01,ACME TECH SALARY CREDIT,,125000.00
"""
    return sample_csv.encode("utf-8")


selected_model = get_default_ollama_model()
currency = "₹"

# --- CLEAN EMERALD SIDEBAR ---
with st.sidebar:
    st.markdown(
        """
        <div class="brand-card">
            <h2>💸 BagCheck</h2>
            <p><b>Vibe-check your receipts.</b></p>
        </div>
        <div class="privacy-pill">🔒 100% On-Device · Zero Snitching</div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "📥 Drop Receipts (PDF / CSV / Excel)",
        type=["pdf", "csv", "xlsx", "xls"],
        help="Supports digital PDFs, CSV, or Excel (not scanned photos). Processed in-memory only.",
    )
    pdf_password = st.text_input("🔑 PDF Lock Code", type="password", placeholder="Optional")

    st.divider()
    cat_mode_label = st.radio(
        "⚡ Sorting Mode",
        ["Hybrid (Rules + AI)", "100% Ollama AI (Benchmark)"],
        index=0,
    )
    cat_mode = "hybrid" if "Hybrid" in cat_mode_label else "ai_only"

    if "df" in st.session_state:
        st.divider()
        st.caption("📊 Quick Flex")
        st.write(f"• **{len(st.session_state['df'])}** receipts scanned")
        exp_only = st.session_state["df"][st.session_state["df"]["type"] == "Expense"]
        if not exp_only.empty:
            top_cat = exp_only.groupby("category")["abs_amount"].sum().idxmax()
            st.write(f"• Top money pit: **{top_cat}**")

        if st.button("🔄 Re-run / Edit Mapping", use_container_width=True):
            st.session_state.pop("df", None)
            st.session_state.pop("stats", None)
            st.session_state.pop("last_qa", None)
            st.rerun()

    if st.session_state.get("demo_mode"):
        if st.button("🚪 Exit Demo Mode", use_container_width=True):
            st.session_state.clear()
            st.rerun()

if uploaded_file and st.session_state.get("active_file") != uploaded_file.name:
    st.session_state["active_file"] = uploaded_file.name
    st.session_state["demo_mode"] = False
    st.session_state.pop("df", None)
    st.session_state.pop("stats", None)
    st.session_state.pop("last_qa", None)

# --- LIVE MONEY TICKER ---
render_money_ticker()

# --- LANDING SCREEN ---
if not uploaded_file and not st.session_state.get("demo_mode"):
    st.markdown(
        """
        <div class="hero-banner">
            <h2 style="margin:0 0 6px 0;">Where did your money actually go? Let's check the receipts. 💸</h2>
            <p style="margin:0; opacity:0.88;">
                Drop any <b>PDF, CSV, or Excel</b> bank statement on the left. <b>BagCheck</b> decodes messy bank formats,
                sorts your UPIs with local AI, and exposes the sneaky leaks draining your wallet.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**📥 Any Bank, Zero Hassle**")
            st.caption("Digital PDFs (even locked ones), CSVs, and Excel—all decoded in seconds.")
    with c2:
        with st.container(border=True):
            st.markdown("**🔒 Gatekept on Your Device**")
            st.caption("Runs locally on Ollama. No cloud servers peeking at your late-night Zomato orders.")
    with c3:
        with st.container(border=True):
            st.markdown("**🔥 Brutally Honest Savings**")
            st.caption("Spots forgotten subscriptions, micro-UPI leaks, and easy ways to keep more cash.")

    st.write("")
    if st.button("🚀 Vibe-Check a Sample Statement", type="primary"):
        st.session_state["demo_mode"] = True
        st.session_state["active_file"] = "sample_statement.csv"
        st.session_state.pop("last_qa", None)
        st.rerun()
    st.stop()

# --- LOAD STATEMENT ---
if st.session_state.get("demo_mode") and not uploaded_file:
    file_name = "sample_statement.csv"
    file_bytes = get_sample_statement_bytes()
    pwd = ""
else:
    file_name = uploaded_file.name
    file_bytes = uploaded_file.getvalue()
    pwd = pdf_password

try:
    raw_df = cached_load(file_name, file_bytes, pwd)
except Exception as e:
    st.error(f"Oof, couldn't open that file: {e}")
    st.stop()

cols = list(raw_df.columns)
guess = auto_map_columns(cols)

# --- SHOW SETUP / COLUMN MAPPER ONLY BEFORE REPORT IS GENERATED ---
if "df" not in st.session_state:
    with st.container(border=True):
        h1, h2 = st.columns([3, 1])
        with h1:
            st.markdown(f"### 🧾 `{file_name}`")
            st.caption(
                f"Ready: **{len(raw_df)} rows** · Date: `{guess['date']}` · "
                f"Details: `{guess['description']}` · Mode: `{guess['mode']}`"
            )
        with h2:
            run_clicked = st.button("⚡ Run the Vibe Check", type="primary", use_container_width=True)

        with st.expander("🛠️ Tweak Column Mapping (only if auto-detection looks wrong)", expanded=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                date_col = st.selectbox("Date Column", cols, index=cols.index(guess["date"]))
            with c2:
                desc_col = st.selectbox("Description / Narration", cols, index=cols.index(guess["description"]))
            with c3:
                amt_mode = st.radio(
                    "Amount Format",
                    ["Split Debit & Credit", "Single Signed Amount"],
                    index=0 if guess["mode"] == "Split Debit & Credit" else 1,
                    horizontal=True,
                )

            if amt_mode == "Split Debit & Credit":
                d_col, cr_col = st.columns(2)
                debit_col = d_col.selectbox("Debit / Withdrawal Column", cols, index=cols.index(guess["debit"]))
                credit_col = cr_col.selectbox("Credit / Deposit Column", cols, index=cols.index(guess["credit"]))
                amount_col = None
            else:
                amount_col = st.selectbox("Signed Amount Column", cols, index=cols.index(guess["amount"]))
                debit_col = credit_col = None

    if run_clicked:
        with st.status("⚡ Running — Vibe-checking your receipts...", expanded=True) as status:
            try:
                norm_df = normalize_dataframe(raw_df, date_col, desc_col, amt_mode, debit_col, credit_col, amount_col)
                if norm_df.empty:
                    status.update(label="❌ Stopped — No valid transactions found.", state="error", expanded=True)
                    st.stop()

                step_box = st.empty()
                step_box.markdown(f"✅ **Step 1/3:** Normalized **{len(norm_df)}** transactions · ⏳ **Step 2/3:** Sorting...")
                prog_bar = st.progress(10, text="Starting AI categorizer...")

                def on_batch(b_idx, total_b, msg):
                    pct = 10 + int((b_idx / max(total_b, 1)) * 65)
                    prog_bar.progress(pct, text=msg)

                categorized, stats = categorize_transactions(norm_df, model=selected_model, mode=cat_mode, progress_cb=on_batch)
                step_box.markdown(
                    f"✅ **Step 1/3:** Normalized **{len(norm_df)}** · "
                    f"✅ **Step 2/3:** Sorted ({stats['rules']} Rules, {stats['ai']} AI) · "
                    f"⏳ **Step 3/3:** Generating Reality Check..."
                )
                prog_bar.progress(85, text="Cooking up AI Reality Check...")

                recurring = detect_recurring(categorized)
                insights = generate_savings_insights(categorized, recurring, model=selected_model, currency=currency)
                prog_bar.progress(100, text="All done!")

                timeout_note = " (Ollama timed out on some batches)" if stats["timed_out"] else ""
                status.update(
                    label=(
                        f"✅ Completed in {stats['elapsed']}s · {stats['rules']} Rules · "
                        f"{stats['ai']} Ollama AI · {stats['fallback']} Fallback{timeout_note}"
                    ),
                    state="complete",
                    expanded=False,
                )
            except Exception as e:
                status.update(label="❌ Stopped — Something went wrong", state="error", expanded=True)
                st.error(f"Stopped due to error: {e}")
                st.stop()

        st.session_state["df"] = categorized
        st.session_state["recurring"] = recurring
        st.session_state["insights"] = insights
        st.session_state["stats"] = stats
        st.session_state.pop("last_qa", None)
        st.rerun()

# --- DASHBOARD ---
if "df" in st.session_state:
    full_df = st.session_state["df"]
    recurring_df = st.session_state["recurring"]

    months = sorted(full_df["date"].dt.to_period("M").astype(str).unique(), reverse=True)
    f1, f2 = st.columns([3, 1])
    with f1:
        st.subheader(f"📊 The Damage Report · `{file_name}`")
        if "stats" in st.session_state:
            s = st.session_state["stats"]
            st.caption(
                f"⚙️ {s['elapsed']}s · {s['rules']} Rules · {s['ai']} via `{selected_model}` · {s['fallback']} Fallback"
            )
    with f2:
        selected_month = st.selectbox("📅 Timeframe", ["All Months"] + months, index=0)

    if selected_month != "All Months":
        df = full_df[full_df["date"].dt.to_period("M").astype(str) == selected_month].copy()
    else:
        df = full_df

    exp_df = df[df["type"] == "Expense"]
    inc_df = df[df["type"] == "Income"]

    total_spend = exp_df["abs_amount"].sum()
    total_income = inc_df["abs_amount"].sum()
    savings_rate = ((total_income - total_spend) / total_income * 100) if total_income > 0 else 0.0

    disc_spend = exp_df[
        exp_df["category"].isin(["Food & Dining", "Shopping", "Subscriptions", "Transport & Fuel"])
    ]["abs_amount"].sum()
    est_rec_savings = disc_spend * 0.15

    # Styled KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""<div class="kpi-card kpi-spend">
                <div class="kpi-label">Damage Done 💀</div>
                <div class="kpi-value">{currency}{total_spend:,.0f}</div>
                <div class="kpi-sub">{len(exp_df)} outgoing txns</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="kpi-card kpi-income">
                <div class="kpi-label">Bag Secured 💰</div>
                <div class="kpi-value">{currency}{total_income:,.0f}</div>
                <div class="kpi-sub">{len(inc_df)} incoming txns</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="kpi-card kpi-rate">
                <div class="kpi-label">Save Vibe ✨</div>
                <div class="kpi-value">{savings_rate:.1f}%</div>
                <div class="kpi-sub">Target: 30%+ healthy</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""<div class="kpi-card kpi-save">
                <div class="kpi-label">Recoverable Bag 🤑</div>
                <div class="kpi-value">{currency}{est_rec_savings:,.0f}</div>
                <div class="kpi-sub">15% of discretionary spend</div>
            </div>""",
            unsafe_allow_html=True,
        )

    # Money Wrapped Behavioral Strip
    wrap = compute_money_wrapped(df)
    st.markdown(
        f"""<div class="wrapped-strip">
            <span>🏆 <b>Health Score:</b> {wrap['score']}/100 ({wrap['vibe']})</span>
            <span>📅 <b>Peak Spend Day:</b> {wrap['top_day']}</span>
            <span>🪙 <b>Micro-UPIs (≤{currency}150):</b> {wrap['micro_count']} txns = {currency}{wrap['micro_total']:,.0f}</span>
            <span>💥 <b>Biggest Hit:</b> {html.escape(wrap['biggest_merch'])} ({currency}{wrap['biggest_amt']:,.0f})</span>
        </div>""",
        unsafe_allow_html=True,
    )

    # Compact 3-Column Bento Chart Grid
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        with st.container(border=True):
            cat_totals = exp_df.groupby("category", as_index=False)["abs_amount"].sum()
            fig_donut = px.pie(
                cat_totals,
                names="category",
                values="abs_amount",
                hole=0.6,
                title="Where the Bag Went 🍕",
                color_discrete_sequence=GREEN_PALETTE,
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent")
            fig_donut.update_layout(
                height=270,
                margin=dict(t=35, b=5, l=5, r=5),
                showlegend=True,
                legend=dict(font=dict(size=10), orientation="h", y=-0.15),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_donut, use_container_width=True)

    with ch2:
        with st.container(border=True):
            monthly = full_df.copy()
            monthly["month"] = monthly["date"].dt.to_period("M").astype(str)
            m_grp = monthly.groupby(["month", "type"], as_index=False)["abs_amount"].sum()
            fig_bar = px.bar(
                m_grp,
                x="month",
                y="abs_amount",
                color="type",
                barmode="group",
                title="In vs. Out 📊",
                color_discrete_map={"Income": "#10b981", "Expense": "#334155"},
            )
            fig_bar.update_layout(
                height=270,
                margin=dict(t=35, b=5, l=5, r=5),
                xaxis_title="",
                yaxis_title="",
                legend=dict(font=dict(size=10), orientation="h", y=1.08),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with ch3:
        with st.container(border=True):
            group_col = "merchant" if "merchant" in exp_df.columns else "description"
            top_m = (
                exp_df.groupby(group_col, as_index=False)["abs_amount"]
                .sum()
                .sort_values("abs_amount", ascending=True)
                .tail(6)
            )
            top_m["short_desc"] = top_m[group_col].str.slice(0, 18)
            fig_merch = px.bar(
                top_m,
                x="abs_amount",
                y="short_desc",
                orientation="h",
                title="Main Money Pits 🕳️",
                color_discrete_sequence=["#10b981"],
            )
            fig_merch.update_layout(
                height=270,
                margin=dict(t=35, b=5, l=5, r=5),
                xaxis_title="",
                yaxis_title="",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_merch, use_container_width=True)

    # AI Reality Check + Recurring Card
    with st.container(border=True):
        st.markdown(f"**🔥 AI Reality Check** *(via `{selected_model}`)*")
        st.markdown(st.session_state["insights"])
        if not recurring_df.empty:
            with st.expander(f"🔁 {len(recurring_df)} Sneaky Recurring Charges"):
                st.dataframe(recurring_df, use_container_width=True, hide_index=True)

    # Receipts Review Section: Split-Pane Date Ledger | Mystery Charges | Calendar View
    with st.container(border=True):
        other_count = int((df["category"] == "Other").sum())
        tab_all, tab_review, tab_cal = st.tabs([
            f"🧾 All Receipts ({len(df)})",
            f"🕵️ Mystery Charges ({other_count})",
            "📅 Calendar View",
        ])

        with tab_all:
            s1, s2 = st.columns([2, 1])
            search_q = s1.text_input("Search receipts", placeholder="e.g., Zomato, Uber, Rent...")
            cat_filter = s2.multiselect("Filter Vibe", CATEGORIES, default=[])

            view_df = df.copy()
            if search_q:
                view_df = view_df[view_df["description"].str.contains(search_q, case=False, na=False)]
            if cat_filter:
                view_df = view_df[view_df["category"].isin(cat_filter)]

            if view_df.empty:
                st.info("No matching receipts found.")
            elif search_q or cat_filter:
                # Flat search results when actively filtering
                display_cols = [c for c in ["date", "merchant", "description", "type", "abs_amount", "category"] if c in view_df.columns]
                edited_flat = st.data_editor(
                    view_df[display_cols],
                    column_config={
                        "date": st.column_config.DateColumn("Date", disabled=True),
                        "merchant": st.column_config.TextColumn("Merchant", disabled=True),
                        "description": st.column_config.TextColumn("Raw Narration", disabled=True),
                        "type": st.column_config.TextColumn("Type", disabled=True),
                        "abs_amount": st.column_config.NumberColumn(f"Amount ({currency})", format="%.2f", disabled=True),
                        "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, required=True),
                    },
                    use_container_width=True,
                    hide_index=True,
                    key="editor_flat",
                )
                if not edited_flat["category"].equals(view_df["category"]):
                    st.session_state["df"].loc[view_df.index, "category"] = edited_flat["category"]
                    st.rerun()
            else:
                # Split-pane Date Ledger: Click a date on the left, view/edit its receipts on the right
                daily_rows = []
                for d_val, grp in view_df.groupby(view_df["date"].dt.date, sort=False):
                    daily_rows.append({
                        "raw_date": d_val,
                        "Date": d_val.strftime("%d %b (%a)"),
                        "Txns": int(len(grp)),
                        f"Spent ({currency})": round(float(grp[grp["type"] == "Expense"]["abs_amount"].sum()), 0),
                    })
                daily_df = pd.DataFrame(daily_rows)

                left_dates, right_txns = st.columns([1, 2.2])
                with left_dates:
                    st.caption("Click a day to inspect receipts")
                    sel = st.dataframe(
                        daily_df[["Date", "Txns", f"Spent ({currency})"]],
                        on_select="rerun",
                        selection_mode="single-row",
                        use_container_width=True,
                        hide_index=True,
                        height=340,
                    )

                sel_idx = sel.selection.rows[0] if sel.selection.rows else 0
                chosen_date = daily_df.iloc[sel_idx]["raw_date"]
                day_grp = view_df[view_df["date"].dt.date == chosen_date]

                with right_txns:
                    day_spent = day_grp[day_grp["type"] == "Expense"]["abs_amount"].sum()
                    day_inc = day_grp[day_grp["type"] == "Income"]["abs_amount"].sum()
                    st.markdown(
                        f"**📅 {chosen_date.strftime('%A, %d %b %Y')}** · "
                        f"Spent: **{currency}{day_spent:,.0f}** · Received: **{currency}{day_inc:,.0f}**"
                    )
                    display_cols = [c for c in ["merchant", "description", "type", "abs_amount", "category"] if c in day_grp.columns]
                    edited_day = st.data_editor(
                        day_grp[display_cols],
                        column_config={
                            "merchant": st.column_config.TextColumn("Merchant", disabled=True),
                            "description": st.column_config.TextColumn("Raw Narration", disabled=True),
                            "type": st.column_config.TextColumn("Type", disabled=True),
                            "abs_amount": st.column_config.NumberColumn(f"Amount ({currency})", format="%.2f", disabled=True),
                            "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, required=True),
                        },
                        use_container_width=True,
                        hide_index=True,
                        height=310,
                        key=f"ed_{chosen_date}",
                    )
                    if not edited_day["category"].equals(day_grp["category"]):
                        st.session_state["df"].loc[day_grp.index, "category"] = edited_day["category"]
                        st.rerun()

        with tab_review:
            review_df = df[df["category"] == "Other"].copy()
            if review_df.empty:
                st.success("No mystery charges left—everything is sorted! ✨")
            else:
                display_cols = [c for c in ["date", "merchant", "description", "type", "abs_amount", "category"] if c in review_df.columns]
                edited_rev = st.data_editor(
                    review_df[display_cols],
                    column_config={
                        "date": st.column_config.DateColumn("Date", disabled=True),
                        "merchant": st.column_config.TextColumn("Merchant", disabled=True),
                        "description": st.column_config.TextColumn("Raw Narration", disabled=True),
                        "type": st.column_config.TextColumn("Type", disabled=True),
                        "abs_amount": st.column_config.NumberColumn(f"Amount ({currency})", format="%.2f", disabled=True),
                        "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, required=True),
                    },
                    use_container_width=True,
                    hide_index=True,
                    key="editor_review",
                )
                if not edited_rev["category"].equals(review_df["category"]):
                    st.session_state["df"].loc[review_df.index, "category"] = edited_rev["category"]
                    st.rerun()

        with tab_cal:
            render_calendar_heatmap(exp_df, currency)

        st.write("")
        st.download_button(
            "⬇️ Export Receipts CSV",
            data=st.session_state["df"].to_csv(index=False).encode("utf-8"),
            file_name="bagcheck_receipts.csv",
            mime="text/csv",
        )

    # Single-Turn Q&A Card (No stacking messages)
    with st.container(border=True):
        st.subheader("☕ Spill the Tea with AI")
        q1, q2, q3 = st.columns(3)
        quick_prompt = None
        if q1.button("💰 Income Intelligence", use_container_width=True):
            quick_prompt = "Give me my income intelligence and top income sources."
        if q2.button("🍕 Food Spend Breakdown", use_container_width=True):
            quick_prompt = "Analyze my food and dining spending with exact numbers and how to reduce it."
        if q3.button("🔁 Find Sneaky Leaks", use_container_width=True):
            quick_prompt = "Which small or recurring expenses are quietly draining my account?"

        in_col, btn_col = st.columns([5, 1])
        typed_q = in_col.text_input(
            "Ask a question",
            placeholder="Ask anything about your income, spending, or savings...",
            label_visibility="collapsed",
        )
        ask_clicked = btn_col.button("Ask ⚡", type="primary", use_container_width=True)

        final_q = quick_prompt or (typed_q.strip() if ask_clicked and typed_q.strip() else None)
        if final_q:
            with st.spinner("Checking your receipts..."):
                answer = ask_financial_qa(df, final_q, selected_model, currency)
            st.session_state["last_qa"] = {"q": final_q, "a": answer}

        if "last_qa" in st.session_state:
            st.info(f"**Q:** {st.session_state['last_qa']['q']}\n\n{st.session_state['last_qa']['a']}")