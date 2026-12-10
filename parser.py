import io
import json
import re
import ollama
import pandas as pd
import pdfplumber

HEADER_KEYWORDS = {
    "date", "txn date", "transaction date", "value date", "posting date",
    "narration", "particulars", "description", "details", "remarks", "transaction remarks",
    "debit", "withdrawal", "dr", "credit", "deposit", "cr",
    "amount", "balance", "closing balance"
}

DATE_TOKEN = r"(?:\d{2}[./-]\d{2}[./-]\d{2,4}|\d{2}[./-][A-Za-z]{3}[./-]\d{2,4}|\d{4}[./-]\d{2}[./-]\d{2})"


def clean_number(val) -> float:
    """Convert messy bank currency strings like '1,45,000.00 Cr' or '(500.00)' to float."""
    if pd.isna(val):
        return 0.0
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "-", "--", "nil"}:
        return 0.0

    is_negative = False
    if s.startswith("(") and s.endswith(")"):
        is_negative = True
        s = s[1:-1]
    if re.search(r"\bdr\b", s.lower()):
        is_negative = True

    s = re.sub(r"[^\d.\-]", "", s)
    if not s or s in {"-", "."}:
        return 0.0
    try:
        num = float(s)
        return -abs(num) if is_negative else num
    except ValueError:
        return 0.0


def find_header_row(df: pd.DataFrame, max_scan: int = 35) -> int:
    """Scan top rows to find where the actual transaction table header begins."""
    best_idx = 0
    best_score = 0
    for idx in range(min(max_scan, len(df))):
        row_vals = [str(v).strip().lower() for v in df.iloc[idx].tolist() if pd.notna(v)]
        score = sum(1 for cell in row_vals if any(kw in cell for kw in HEADER_KEYWORDS))
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx if best_score >= 2 else 0


def _extract_pdf_layout_lines(pdf) -> pd.DataFrame:
    """Universal layout-preserved line parser for HDFC, ICICI, SBI, Axis PDFs."""
    txn_start = re.compile(rf"^\s*(?:\d{{1,5}}\s+|[A-Z0-9]{{4,12}}\s+)?({DATE_TOKEN})\s+(.*)")
    amt_pattern = re.compile(r"[\d,]+\.\d{2}(?:\s*(?:Cr|Dr|CR|DR))?")
    skip_phrases = (
        "PageNo.:", "Page No", "AccountBranch", "Date Narration", "HDFC BANK", "ICICI Bank",
        "Statementof account", "Statement of account", "ClosingBalance", "Opening Balance",
        "Contents of this statement", "Registered Office", "S No.", "Transaction Remarks",
        "Never share your OTP", "www.icici.bank.in", "Dial your Bank", "Please call from",
        "Legends for transactions", "This is a system generated", "Sincerly,", "Team ICICI",
        "STATEMENTSUMMARY", "HDFCBANKLIMITED",
    )

    first_row_is_credit = False
    words = pdf.pages[0].extract_words()
    w_x = next((w["x0"] for w in words if any(k in w["text"].lower() for k in ["withdrawal", "debit"])), None)
    d_x = next((w["x0"] for w in words if any(k in w["text"].lower() for k in ["deposit", "credit"])), None)
    col_midpoint = (w_x + d_x) / 2 if (w_x and d_x) else None

    rows = []
    for page_idx, page in enumerate(pdf.pages):
        txt = page.extract_text(layout=True) or ""
        current = None
        for line in txt.splitlines():
            stripped = line.strip()
            if not stripped or any(k.lower() in stripped.lower() for k in skip_phrases):
                continue
            if "Legends for transactions" in stripped or "STATEMENTSUMMARY" in stripped:
                break

            m = txn_start.match(line)
            if m:
                date_str, rest = m.group(1), m.group(2)
                nums = amt_pattern.findall(rest)
                if len(nums) >= 2:
                    if current:
                        rows.append(current)

                    raw_amt = nums[-2]
                    txn_amt = abs(clean_number(raw_amt))
                    bal = abs(clean_number(nums[-1]))

                    narration_part = re.sub(rf"\s+\d{{10,20}}\s+{DATE_TOKEN}.*$", "", rest).strip()
                    if narration_part == rest.strip():
                        narration_part = re.sub(r"(?:^|\s+)[\d,]+\.\d{2}.*$", "", rest).strip()

                    explicit_cr = "cr" in raw_amt.lower()
                    explicit_dr = "dr" in raw_amt.lower()

                    if not rows and page_idx == 0 and col_midpoint and not (explicit_cr or explicit_dr):
                        amt_clean_str = raw_amt.split()[0]
                        amt_word = next((w for w in words if w["text"] == amt_clean_str and w["x0"] > (w_x - 30)), None)
                        if amt_word and amt_word["x0"] >= col_midpoint:
                            first_row_is_credit = True

                    current = {
                        "Date": date_str,
                        "Narration": narration_part,
                        "txn_amt": txn_amt,
                        "ClosingBalance": bal,
                        "explicit_cr": explicit_cr,
                        "explicit_dr": explicit_dr,
                    }
                    continue
            if current and len(stripped) < 75:
                current["Narration"] += " " + stripped
        if current:
            rows.append(current)

    if not rows:
        return pd.DataFrame()

    for i, r in enumerate(rows):
        if r["explicit_cr"]:
            r["DepositAmt."], r["WithdrawalAmt."] = r["txn_amt"], 0.0
        elif r["explicit_dr"]:
            r["WithdrawalAmt."], r["DepositAmt."] = r["txn_amt"], 0.0
        elif i == 0:
            r["DepositAmt."] = r["txn_amt"] if first_row_is_credit else 0.0
            r["WithdrawalAmt."] = 0.0 if first_row_is_credit else r["txn_amt"]
        else:
            prev_bal = rows[i - 1]["ClosingBalance"]
            if abs((prev_bal + r["txn_amt"]) - r["ClosingBalance"]) < 0.05:
                r["DepositAmt."], r["WithdrawalAmt."] = r["txn_amt"], 0.0
            else:
                r["WithdrawalAmt."], r["DepositAmt."] = r["txn_amt"], 0.0

    return pd.DataFrame(rows)[["Date", "Narration", "WithdrawalAmt.", "DepositAmt.", "ClosingBalance"]]


def _extract_pdf_ollama_fallback(pdf, model: str = "llama3.2") -> pd.DataFrame:
    """Last-resort universal parser: ask local Ollama to extract transactions from raw page text."""
    extracted = []
    client = ollama.Client(timeout=20.0)
    for page in pdf.pages[:10]:
        txt = (page.extract_text() or "").strip()
        if not txt:
            continue
        prompt = (
            "Extract all bank transactions from this statement page.\n"
            'Return ONLY valid JSON: {"transactions": [{"date": "DD/MM/YYYY", "description": "...", "debit": 0.0, "credit": 0.0}]}\n\n'
            f"Page Text:\n{txt[:3500]}"
        )
        try:
            resp = client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.0, "num_predict": 600},
            )
            m = re.search(r"\{.*\}", resp["message"]["content"], re.S)
            data = json.loads(m.group(0)) if m else {}
            for t in data.get("transactions", []):
                extracted.append({
                    "Date": t.get("date", ""),
                    "Narration": t.get("description", ""),
                    "WithdrawalAmt.": t.get("debit", 0.0),
                    "DepositAmt.": t.get("credit", 0.0),
                })
        except Exception:
            continue
    return pd.DataFrame(extracted)


def _extract_pdf_tables(file_bytes: bytes, password: str | None = None) -> pd.DataFrame:
    """3-layer PDF extractor: packed-cell layout -> tables with actual dates -> universal line/Ollama fallback."""
    all_rows = []
    open_kwargs = {"password": password} if password else {}

    with pdfplumber.open(io.BytesIO(file_bytes), **open_kwargs) as pdf:
        has_packed_cells = False
        for page in pdf.pages[:2]:
            for table in page.extract_tables():
                for row in table:
                    if any(c and c.count("\n") >= 3 for c in row):
                        has_packed_cells = True
                        break

        if has_packed_cells:
            df_layout = _extract_pdf_layout_lines(pdf)
            if not df_layout.empty:
                return df_layout

        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    cleaned = [c.replace("\n", " ").strip() if c else "" for c in row]
                    if any(cleaned):
                        all_rows.append(cleaned)

        # Count rows that actually contain a date (ignores header-only table captures like ICICI)
        date_rows = sum(1 for r in all_rows if re.search(DATE_TOKEN, " ".join(r)))
        if date_rows < 3:
            df_layout = _extract_pdf_layout_lines(pdf)
            if not df_layout.empty:
                return df_layout

            df_ai = _extract_pdf_ollama_fallback(pdf)
            if not df_ai.empty:
                return df_ai

    if not all_rows:
        raise ValueError("No transaction tables or date-formatted lines found in this PDF.")

    max_cols = max(len(r) for r in all_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in all_rows]
    raw_df = pd.DataFrame(padded)
    hdr_idx = find_header_row(raw_df)
    raw_df.columns = [str(c).strip() or f"Col_{i}" for i, c in enumerate(raw_df.iloc[hdr_idx])]
    return raw_df.iloc[hdr_idx + 1:].reset_index(drop=True)


def load_raw_statement(file_name: str, file_bytes: bytes, password: str | None = None) -> pd.DataFrame:
    """Load CSV, Excel, or PDF into a raw DataFrame with detected headers."""
    ext = file_name.lower().rsplit(".", 1)[-1]

    if ext == "csv":
        raw_df = pd.read_csv(io.BytesIO(file_bytes), header=None, dtype=str, skip_blank_lines=True)
        hdr_idx = find_header_row(raw_df)
        raw_df.columns = [str(c).strip() or f"Col_{i}" for i, c in enumerate(raw_df.iloc[hdr_idx])]
        return raw_df.iloc[hdr_idx + 1:].reset_index(drop=True)

    elif ext in {"xlsx", "xls"}:
        raw_df = pd.read_excel(io.BytesIO(file_bytes), header=None, dtype=str)
        hdr_idx = find_header_row(raw_df)
        raw_df.columns = [str(c).strip() or f"Col_{i}" for i, c in enumerate(raw_df.iloc[hdr_idx])]
        return raw_df.iloc[hdr_idx + 1:].reset_index(drop=True)

    elif ext == "pdf":
        return _extract_pdf_tables(file_bytes, password=password or None)

    raise ValueError(f"Unsupported file type: .{ext}")


def auto_map_columns(columns: list[str]) -> dict:
    """Guess standard columns from bank-specific headers."""
    cols_lower = {c: str(c).lower() for c in columns}

    def pick(keywords, exclude=None):
        exclude = exclude or set()
        for col, low in cols_lower.items():
            if col in exclude:
                continue
            if any(kw in low for kw in keywords):
                return col
        return None

    date_col = pick(["txn date", "transaction date", "value date", "date"])
    desc_col = pick(["narration", "particulars", "transaction remarks", "remarks", "description", "details"], exclude={date_col})
    debit_col = pick(["debit", "withdrawal", "dr"], exclude={date_col, desc_col})
    credit_col = pick(["credit", "deposit", "cr"], exclude={date_col, desc_col, debit_col})
    amount_col = pick(["amount", "txn amount"], exclude={date_col, desc_col, debit_col, credit_col})

    mode = "Split Debit & Credit" if (debit_col and credit_col) else "Single Signed Amount"
    return {
        "date": date_col or columns[0],
        "description": desc_col or (columns[1] if len(columns) > 1 else columns[0]),
        "mode": mode,
        "debit": debit_col or columns[0],
        "credit": credit_col or columns[0],
        "amount": amount_col or columns[-1],
    }


def normalize_dataframe(
    df: pd.DataFrame,
    date_col: str,
    desc_col: str,
    mode: str,
    debit_col: str | None = None,
    credit_col: str | None = None,
    amount_col: str | None = None,
) -> pd.DataFrame:
    """Normalize any bank DataFrame into canonical columns: date, description, amount, type."""
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    out["description"] = df[desc_col].fillna("").astype(str).str.strip()

    if mode == "Split Debit & Credit" and debit_col and credit_col:
        debits = df[debit_col].apply(clean_number).abs()
        credits = df[credit_col].apply(clean_number).abs()
        out["amount"] = credits - debits
    else:
        out["amount"] = df[amount_col].apply(clean_number)

    out = out.dropna(subset=["date"])
    out = out[(out["amount"] != 0.0) & (out["description"] != "")].copy()
    out["type"] = out["amount"].apply(lambda x: "Income" if x > 0 else "Expense")
    out["abs_amount"] = out["amount"].abs()
    out = out.sort_values("date", ascending=False).reset_index(drop=True)
    return out