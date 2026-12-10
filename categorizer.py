import json
import os
import re
import time
import urllib.request
import ollama
import pandas as pd
import streamlit as st

CATEGORIES = [
    "Food & Dining",
    "Groceries",
    "Subscriptions",
    "Utilities",
    "Transport & Fuel",
    "Shopping",
    "Rent & Housing",
    "Health & Medical",
    "Transfers & UPI",
    "Salary & Income",
    "Other",
]

KEYWORD_RULES = [
    (r"zomato|swiggy|starbucks|cafe|restaurant|mcdonald|dominos|kfc|dining|bakery|hotel|bhavan|tiffin|mess|chai|tea|coffee|sweets|biryani|pizza|burger|food|eat|hungerbox|eatgood", "Food & Dining"),
    (r"zepto|blinkit|instamart|bigbasket|dmart|grocery|supermarket|super\b|mart\b|kirana|provision|fresh|milk|dairy|veg|fruits|bazaar", "Groceries"),
    (r"netflix|spotify|youtube|prime|hotstar|apple\.com|icloud|openai|chatgpt|gym|membership|cult|playo|pvr|inox|bigtree", "Subscriptions"),
    (r"bescom|electricity|water|gas|airtel|jio|vi |vodafone|broadband|fiber|recharge|billpay|dth|tata play|power|asianet", "Utilities"),
    (r"uber|ola|rapido|metro|irctc|redbus|fuel|petrol|petro|diesel|hpcl|bpcl|iocl|fastag|parking|shell|indian oil|auto|cab", "Transport & Fuel"),
    (r"amazon|flipkart|myntra|ajio|nykaa|decathlon|ikea|zara|mall|retail|electronic|store|traders|enterprises|fashion|trends|lenskart", "Shopping"),
    (r"\brent\b|maintenance|nobroker|housing|society|brokerage|\bemi\b|loan|chqs", "Rent & Housing"),
    (r"pharmacy|apollo|pharmeasy|1mg|hospital|clinic|dental|lab|medical|medplus|health", "Health & Medical"),
    (r"salary|payroll|stipend|dividend|interest|refund|cashback|credit trxn", "Salary & Income"),
]


def _get_secret(key: str) -> str | None:
    if os.getenv(key):
        return os.getenv(key)
    try:
        return st.secrets.get(key)
    except Exception:
        return None


def _llm_chat(prompt: str, model: str, max_tokens: int = 250, timeout: float = 30.0) -> str:
    """Auto-route: Groq Cloud -> Gemini Cloud -> Local Ollama."""
    groq_key = _get_secret("GROQ_API_KEY")
    if groq_key:
        payload = json.dumps({
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {groq_key}",
                "Content-Type": "application/json",
                "User-Agent": "BagCheck/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    gemini_key = _get_secret("GEMINI_API_KEY")
    if gemini_key:
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": max_tokens},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    # Local Ollama fallback
    resp = ollama.Client(timeout=timeout).chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1, "num_predict": max_tokens},
    )
    return resp["message"]["content"]


def extract_merchant(description: str) -> str:
    desc = re.sub(r"\s+", " ", str(description)).strip()
    if "UPI/" in desc.upper():
        after_upi = desc.split("UPI/", 1)[1]
        merchant = after_upi.split("/")[0].strip()
        if merchant:
            return merchant
    if desc.upper().startswith("UPI-"):
        parts = desc.split("-")
        if len(parts) >= 2 and parts[1].strip():
            merchant = re.split(r"HDFCBANK|Stateaccount|GSTN:", parts[1].strip(), flags=re.IGNORECASE)[0].strip()
            return merchant or desc[:35]
    return desc[:40].strip()


def rule_based_category(description: str, merchant: str, tx_type: str) -> str | None:
    low_full = description.lower()
    low_merch = merchant.lower()

    for pattern, category in KEYWORD_RULES:
        if re.search(pattern, low_merch):
            return category

    if tx_type == "Income":
        if any(k in low_full for k in ["salary", "payroll", "stipend", "dividend", "interest", "credit trxn"]):
            return "Salary & Income"
        return "Transfers & UPI"

    for pattern, category in KEYWORD_RULES:
        if re.search(pattern, low_full):
            return category

    if re.search(r"-\d{10}@", low_full) or "xxxxxxxx" in low_merch:
        return "Transfers & UPI"

    return None


def ollama_batch_categorize(merchants: list[str], model: str, progress_cb=None) -> tuple[dict[str, str], bool]:
    results = {}
    batch_size = 15
    total_batches = (len(merchants) + batch_size - 1) // batch_size
    timed_out = False

    for b_idx, i in enumerate(range(0, len(merchants), batch_size), start=1):
        batch = merchants[i : i + batch_size]
        if progress_cb:
            progress_cb(b_idx, total_batches, f"Sorting batch {b_idx}/{total_batches} ({len(batch)} merchants)...")

        lines = "\n".join(f"{idx}: {m}" for idx, m in enumerate(batch))
        prompt = (
            f"Assign each numbered merchant to one category from: {CATEGORIES}.\n"
            f"Person names = 'Transfers & UPI'. Reply ONLY with JSON like {{\"0\": \"Category\"}}.\n\n"
            f"{lines}"
        )
        try:
            raw_text = _llm_chat(prompt, model=model, max_tokens=220, timeout=30.0)
            m = re.search(r"\{.*\}", raw_text, re.S)
            parsed = json.loads(m.group(0)) if m else {}
            for idx, m_name in enumerate(batch):
                cat = parsed.get(str(idx), "Other")
                results[m_name] = cat if cat in CATEGORIES else "Other"
        except Exception:
            timed_out = True
            for m_name in merchants[i:]:
                results[m_name] = None
            break

    return results, timed_out


def categorize_transactions(df: pd.DataFrame, model: str, mode: str = "hybrid", progress_cb=None) -> tuple[pd.DataFrame, dict]:
    start_t = time.time()
    df = df.copy()
    df["merchant"] = df["description"].apply(extract_merchant)

    if mode == "hybrid":
        df["category"] = [
            rule_based_category(r["description"], r["merchant"], r["type"])
            for _, r in df.iterrows()
        ]
        df["cat_source"] = df["category"].apply(lambda c: "Rule" if pd.notna(c) else None)
    else:
        df["category"] = None
        df["cat_source"] = None

    unknown_df = df[df["category"].isna()]
    timed_out = False
    if not unknown_df.empty:
        limit = 30 if mode == "hybrid" else len(unknown_df["merchant"].unique())
        target_merchants = (
            unknown_df.groupby("merchant")["abs_amount"]
            .sum()
            .sort_values(ascending=False)
            .head(limit)
            .index.tolist()
        )
        ai_map, timed_out = ollama_batch_categorize(target_merchants, model=model, progress_cb=progress_cb)

        def resolve_row(r):
            if pd.notna(r["category"]):
                return r["category"], r["cat_source"]
            ai_cat = ai_map.get(r["merchant"])
            if ai_cat:
                return ai_cat, "AI"
            fallback_cat = "Transfers & UPI" if "UPI" in r["description"].upper() else "Other"
            return fallback_cat, "Fallback"

        resolved = df.apply(resolve_row, axis=1)
        df["category"] = [x[0] for x in resolved]
        df["cat_source"] = [x[1] for x in resolved]

    stats = {
        "total": len(df),
        "rules": int((df["cat_source"] == "Rule").sum()),
        "ai": int((df["cat_source"] == "AI").sum()),
        "fallback": int((df["cat_source"] == "Fallback").sum()),
        "timed_out": timed_out,
        "elapsed": round(time.time() - start_t, 1),
    }
    return df, stats


def detect_recurring(df: pd.DataFrame) -> pd.DataFrame:
    exp = df[df["type"] == "Expense"].copy()
    if exp.empty:
        return pd.DataFrame()

    key_col = "merchant" if "merchant" in exp.columns else "description"
    exp["merchant_key"] = exp[key_col].str.lower().str.replace(r"[^a-z\s]", " ", regex=True).str.strip()
    exp = exp[exp["merchant_key"] != ""]

    grouped = (
        exp.groupby("merchant_key")
        .agg(count=("abs_amount", "count"), avg_amount=("abs_amount", "mean"), std=("abs_amount", "std"))
        .reset_index()
    )
    grouped["std"] = grouped["std"].fillna(0.0)
    recurring = grouped[(grouped["count"] >= 2) & (grouped["std"] <= grouped["avg_amount"] * 0.15)]
    return recurring.sort_values("avg_amount", ascending=False).reset_index(drop=True)


def compute_money_wrapped(df: pd.DataFrame) -> dict:
    exp = df[df["type"] == "Expense"].copy()
    inc = df[df["type"] == "Income"].copy()

    total_spend = exp["abs_amount"].sum()
    total_income = inc["abs_amount"].sum()
    sav_rate = ((total_income - total_spend) / total_income * 100) if total_income > 0 else 0.0

    score = max(10, min(98, int(40 + sav_rate * 1.2)))
    if sav_rate >= 35:
        vibe = "Savings Architect 💎"
    elif sav_rate >= 15:
        vibe = "Balanced Spender ⚖️"
    else:
        vibe = "Living on the Edge 🔥"

    top_day = "N/A"
    if not exp.empty:
        exp["weekday"] = exp["date"].dt.day_name()
        top_day = exp.groupby("weekday")["abs_amount"].sum().idxmax()

    micro = exp[exp["abs_amount"] <= 150]
    micro_count = int(len(micro))
    micro_total = float(micro["abs_amount"].sum())

    biggest_merch, biggest_amt = "None", 0.0
    if not exp.empty:
        idx_max = exp["abs_amount"].idxmax()
        biggest_merch = str(exp.loc[idx_max, "merchant" if "merchant" in exp.columns else "description"])[:22]
        biggest_amt = float(exp.loc[idx_max, "abs_amount"])

    return {
        "score": score,
        "vibe": vibe,
        "top_day": top_day,
        "micro_count": micro_count,
        "micro_total": micro_total,
        "biggest_merch": biggest_merch,
        "biggest_amt": biggest_amt,
    }


def generate_savings_insights(df: pd.DataFrame, recurring_df: pd.DataFrame, model: str, currency: str) -> str:
    exp = df[df["type"] == "Expense"]
    inc = df[df["type"] == "Income"]

    total_spend = exp["abs_amount"].sum()
    total_income = inc["abs_amount"].sum()
    cat_summary = exp.groupby("category")["abs_amount"].sum().sort_values(ascending=False).round(0).to_dict()
    group_col = "merchant" if "merchant" in exp.columns else "description"
    top_merchants = exp.groupby(group_col)["abs_amount"].sum().sort_values(ascending=False).head(8).round(0).to_dict()
    rec_list = recurring_df.head(5).to_dict(orient="records") if not recurring_df.empty else []

    prompt = f"""You are a sharp personal finance advisor. Give 4 concrete, specific savings recommendations.
Currency: {currency} | Income: {total_income:,.0f} | Spend: {total_spend:,.0f}
Categories: {json.dumps(cat_summary)}
Top Merchants: {json.dumps(top_merchants)}
Recurring: {json.dumps(rec_list)}
Rules: Focus on discretionary spend (Food, Shopping, Subscriptions, Travel), NOT Rent. Use exact numbers. 4 short bullets."""

    try:
        return _llm_chat(prompt, model=model, max_tokens=280, timeout=45.0)
    except Exception:
        disc_cats = {k: v for k, v in cat_summary.items() if k not in {"Rent & Housing", "Transfers & UPI"}}
        top_cat = max(disc_cats, key=disc_cats.get) if disc_cats else "Food & Dining"
        top_amt = disc_cats.get(top_cat, 0)
        return (
            f"- **Discretionary Hotspot:** Outside of rent/transfers, your top spend is **{top_cat}** at **{currency}{top_amt:,.0f}**.\n"
            f"- **Easy Monthly Win:** Trimming **15%** from {top_cat} puts **~{currency}{top_amt * 0.15:,.0f}** back in your pocket.\n"
            f"- **Recurring Check:** Review the **{len(recurring_df)}** repeat merchants below for unused subscriptions or frequent micro-spends."
        )


def ask_financial_qa(df: pd.DataFrame, question: str, model: str, currency: str) -> str:
    exp = df[df["type"] == "Expense"]
    inc = df[df["type"] == "Income"]

    group_col = "merchant" if "merchant" in df.columns else "description"
    inc_sources = inc.groupby(group_col)["abs_amount"].sum().sort_values(ascending=False).head(8).round(0).to_dict()
    exp_cats = exp.groupby("category")["abs_amount"].sum().sort_values(ascending=False).round(0).to_dict()
    top_exp = exp.groupby(group_col)["abs_amount"].sum().sort_values(ascending=False).head(8).round(0).to_dict()

    total_inc = float(inc["abs_amount"].sum())
    total_exp = float(exp["abs_amount"].sum())

    prompt = f"""You are BagCheck AI. Answer the user's question concisely using ONLY these verified numbers.
Currency: {currency}
Total Income: {total_inc:,.0f} ({len(inc)} txns)
Income Sources: {json.dumps(inc_sources)}
Total Expenses: {total_exp:,.0f} ({len(exp)} txns)
Expense Categories: {json.dumps(exp_cats)}
Top Expense Merchants: {json.dumps(top_exp)}

Question: {question}"""

    try:
        return _llm_chat(prompt, model=model, max_tokens=240, timeout=60.0)
    except Exception:
        if "income" in question.lower() or "salary" in question.lower():
            lines = "\n".join(f"- **{k}:** {currency}{v:,.0f}" for k, v in inc_sources.items())
            return f"**Income Summary ({currency}{total_inc:,.0f} total):**\n{lines}"
        top_cat = max(exp_cats, key=exp_cats.get) if exp_cats else "N/A"
        return (
            f"*(AI timed out—here's the instant math)*\n"
            f"- **Total Income:** {currency}{total_inc:,.0f} | **Total Spend:** {currency}{total_exp:,.0f}\n"
            f"- **Top Spend Category:** {top_cat} ({currency}{exp_cats.get(top_cat, 0):,.0f})"
        )