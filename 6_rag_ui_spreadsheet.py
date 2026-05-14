import hashlib
import json
import os
import re
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

INDEX_ROOT = Path(".indices_ui")
INDEX_ROOT.mkdir(exist_ok=True)

LLAMA_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLAMA_BASE_URL = "https://openrouter.ai/api/v1"
LLAMA_MODEL = "meta-llama/llama-3-8b-instruct"


def get_llm(temperature: float = 0):
    if not LLAMA_API_KEY:
        raise ValueError("Missing OPENROUTER_API_KEY in environment.")
    return ChatOpenAI(
        api_key=LLAMA_API_KEY,
        base_url=LLAMA_BASE_URL,
        model=LLAMA_MODEL,
        temperature=temperature,
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def index_key(
    pdf_path: Path,
    chunk_size: int,
    chunk_overlap: int,
    embed_model_name: str,
) -> str:
    meta = {
        "pdf_sha256": file_sha256(pdf_path),
        "pdf_size": pdf_path.stat().st_size,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embed_model_name,
        "format": "v1",
    }
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()


def build_or_load_vectorstore(
    pdf_path: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    embed_model_name: str = "text-embedding-3-small",
    force_rebuild: bool = False,
):
    key = index_key(pdf_path, chunk_size, chunk_overlap, embed_model_name)
    index_dir = INDEX_ROOT / key
    emb = OpenAIEmbeddings(model=embed_model_name)

    if index_dir.exists() and not force_rebuild:
        return FAISS.load_local(str(index_dir), emb, allow_dangerous_deserialization=True)

    docs = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splits = splitter.split_documents(docs)
    vs = FAISS.from_documents(splits, emb)
    index_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(index_dir))
    return vs


def format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)


def get_rag_chain(vectorstore):
    llm = get_llm(temperature=0)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer only using the retrieved context. If the answer is not in context, say you don't know."),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )
    parallel = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )
    return parallel | prompt | llm | StrOutputParser()


def load_spreadsheet(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        return sanitize_dataframe_for_streamlit(df)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(uploaded_file)
        return sanitize_dataframe_for_streamlit(df)
    raise ValueError("Unsupported file type. Please upload CSV or XLSX.")


def _stringify_for_arrow(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace")
    return str(value)


def _is_unnamed_column(name) -> bool:
    return bool(re.match(r"^Unnamed:\s*\d+$", str(name)))


def _normalize_header_value(value, idx: int) -> str:
    if value is None:
        return f"column_{idx + 1}"
    try:
        if pd.isna(value):
            return f"column_{idx + 1}"
    except Exception:
        pass
    text = str(value).strip()
    return text if text else f"column_{idx + 1}"


def _deduplicate_column_names(columns) -> list:
    seen = {}
    deduped = []
    for col in columns:
        if col not in seen:
            seen[col] = 1
            deduped.append(col)
            continue
        seen[col] += 1
        deduped.append(f"{col}_{seen[col]}")
    return deduped


def _score_header_row(row: pd.Series, num_cols: int) -> float:
    values = []
    for value in row.tolist():
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except Exception:
            pass
        text = str(value).strip()
        if text:
            values.append(text)
    if not values:
        return -1.0
    non_empty_ratio = len(values) / num_cols
    unique_ratio = len(set(values)) / len(values)
    alpha_count = sum(any(ch.isalpha() for ch in text) for text in values)
    return (2.0 * non_empty_ratio) + unique_ratio + (0.05 * alpha_count)


def _promote_likely_header_row(df: pd.DataFrame, max_scan_rows: int = 25) -> pd.DataFrame:
    if df.empty:
        return df
    unnamed_count = sum(_is_unnamed_column(c) for c in df.columns)
    if unnamed_count / max(1, len(df.columns)) < 0.5:
        return df

    limit = min(len(df), max_scan_rows)
    best_idx = None
    best_score = -1.0

    for i in range(limit):
        row = df.iloc[i]
        score = _score_header_row(row, num_cols=len(df.columns))
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx is None:
        return df

    header_row = df.iloc[best_idx].tolist()
    columns = [_normalize_header_value(value, idx) for idx, value in enumerate(header_row)]
    columns = _deduplicate_column_names(columns)

    body = df.iloc[best_idx + 1:].copy()
    body.columns = columns
    body = body.reset_index(drop=True)
    return body


def _is_index_artifact_series(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return False
    integer_like = (valid % 1 == 0).all()
    if not integer_like:
        return False
    diffs = valid.diff().dropna()
    return bool((diffs == 1).all())


def _coerce_numeric_when_possible(series: pd.Series, threshold: float = 0.9) -> pd.Series:
    if not pd.api.types.is_object_dtype(series):
        return series

    non_null = series.dropna()
    if non_null.empty:
        return series

    cleaned_non_null = (
        non_null.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    parsed_non_null = pd.to_numeric(cleaned_non_null, errors="coerce")
    if parsed_non_null.notna().mean() < threshold:
        return series

    cleaned_full = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned_full, errors="coerce")


def _drop_sparse_rows(df: pd.DataFrame, min_non_null_ratio: float = 0.2) -> pd.DataFrame:
    if df.empty:
        return df
    required_non_null = max(1, int(len(df.columns) * min_non_null_ratio))
    return df.dropna(axis=0, thresh=required_non_null).reset_index(drop=True)


def sanitize_dataframe_for_streamlit(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = _promote_likely_header_row(df.copy())

    unnamed_cols = [
        c for c in cleaned.columns if _is_unnamed_column(c) and _is_index_artifact_series(cleaned[c])
    ]
    if unnamed_cols:
        cleaned = cleaned.drop(columns=unnamed_cols)

    for col in cleaned.columns:
        cleaned[col] = _coerce_numeric_when_possible(cleaned[col])

    cleaned = _drop_sparse_rows(cleaned, min_non_null_ratio=0.2)

    for col in cleaned.columns:
        series = cleaned[col]
        if not pd.api.types.is_object_dtype(series):
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue
        types = {bytes if isinstance(v, (bytes, bytearray, memoryview)) else type(v) for v in non_null}
        if len(types) > 1 or bytes in types:
            cleaned[col] = series.map(_stringify_for_arrow)

    return cleaned


def dataframe_context(df: pd.DataFrame, max_rows: int = 25) -> str:
    sample = df.head(max_rows).to_csv(index=False)
    dtypes = df.dtypes.astype(str).to_dict()
    numeric_summary = df.describe(include="all").fillna("").astype(str).to_string()
    return (
        f"Columns and dtypes: {dtypes}\n\n"
        f"Row count: {len(df)}\n\n"
        f"Preview (first {max_rows} rows CSV):\n{sample}\n\n"
        f"Summary stats:\n{numeric_summary}"
    )


def _to_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


# ── FIX 1: Word-boundary matching to prevent "9" matching inside "90" ────────
def _find_column_in_question(columns, question: str):
    q = question.lower()
    by_len = sorted(columns, key=lambda c: len(str(c)), reverse=True)
    for col in by_len:
        col_str = str(col).lower()
        pattern = r'\b' + re.escape(col_str) + r'\b'
        if re.search(pattern, q):
            return col
    return None


# ── FIX 2: Context-aware scoring so % beats Total on percentage questions ─────
def _pick_numeric_column(df: pd.DataFrame, question: str, forced_column: Optional[str] = None):
    if forced_column and forced_column in df.columns:
        if _to_numeric_series(df[forced_column]).notna().any():
            return forced_column
        return None

    explicit = _find_column_in_question(df.columns, question)
    if explicit is not None and _to_numeric_series(df[explicit]).notna().any():
        return explicit

    q = question.lower()
    question_asks_percent = any(k in q for k in ["%", "percent", "percentage"])

    KEYWORD_SCORES = {
        "%":          300 if question_asks_percent else 100,
        "percentage": 300 if question_asks_percent else 100,
        "percent":    300 if question_asks_percent else 100,
        "marks":      80,
        "mark":       80,
        "score":      80,
        "total":      30,   # lowered so % beats it on percent questions
    }

    ranked_cols = []
    for c in df.columns:
        cl = str(c).lower()
        score = 0

        for kw, kw_score in KEYWORD_SCORES.items():
            if kw in cl:
                score += kw_score

        # Penalise plain numeric column names like "1", "2", "3"
        if re.fullmatch(r"\d+(\.\d+)?", cl):
            score -= 50

        valid_numeric = _to_numeric_series(df[c]).notna().sum()
        score += valid_numeric

        ranked_cols.append((score, c))

    ranked_cols.sort(reverse=True)
    return ranked_cols[0][1] if ranked_cols else None


def _detect_comparison(question: str):
    q = question.lower()
    value_match = re.search(r"(-?\d+(?:\.\d+)?)", q)
    if not value_match:
        return None
    value = float(value_match.group(1))

    if any(k in q for k in ["more than", "greater than", "above", "over", ">"]):
        return "gt", value
    if any(k in q for k in ["less than", "below", "under", "<"]):
        return "lt", value
    if any(k in q for k in ["at least", ">="]):
        return "ge", value
    if any(k in q for k in ["at most", "<="]):
        return "le", value
    if any(k in q for k in ["equal", "equals", "==", "exactly"]):
        return "eq", value
    return None


def _detect_aggregation(question: str):
    q = question.lower()
    if any(k in q for k in ["how many", "number of", "count"]):
        return "count"
    if any(k in q for k in ["average", "avg", "mean"]):
        return "mean"
    if any(k in q for k in ["sum", "total"]):
        return "sum"
    if any(k in q for k in ["maximum", "max", "highest", "top"]):
        return "max"
    if any(k in q for k in ["minimum", "min", "lowest"]):
        return "min"
    if any(k in q for k in ["show", "list", "which", "who"]):
        return "list"
    return None


# ── FIX 3: All aggregation branches now return "data" with matching rows ──────
def run_nl_sheet_operation(df: pd.DataFrame, question: str, forced_column: Optional[str] = None):
    agg = _detect_aggregation(question)
    comp = _detect_comparison(question)
    col = _pick_numeric_column(df, question, forced_column=forced_column)

    if col is None:
        return {
            "status": "error",
            "text": "Could not find a valid numeric column. Select a numeric column explicitly.",
            "intent": {"aggregation": agg, "comparison": comp, "column": None},
        }

    numeric = _to_numeric_series(df[col])
    base = df[numeric.notna()].copy()
    base_numeric = numeric[numeric.notna()]
    dropped_non_numeric = int(len(df) - len(base))

    filtered = base
    filtered_numeric = base_numeric
    if comp is not None:
        op, value = comp
        if op == "gt":
            mask = base_numeric > value
        elif op == "lt":
            mask = base_numeric < value
        elif op == "ge":
            mask = base_numeric >= value
        elif op == "le":
            mask = base_numeric <= value
        else:
            mask = base_numeric == value
        filtered = base[mask]
        filtered_numeric = base_numeric[mask]

    intent = {"aggregation": agg, "comparison": comp, "column": col}
    diagnostics = (
        f"Rows analyzed: {len(df)}. Numeric rows in `{col}`: {len(base)}."
        + (f" Dropped non-numeric rows: {dropped_non_numeric}." if dropped_non_numeric else "")
    )

    if agg == "count":
        return {
            "status": "ok",
            "text": f"Count = {int(len(filtered))} (column used: `{col}`)",
            "data": filtered.head(200),          # ← shows matching rows
            "intent": intent,
            "diagnostics": diagnostics,
        }
    if agg == "mean":
        if filtered_numeric.empty:
            return {"status": "ok", "text": "No matching rows for this condition.", "intent": intent, "diagnostics": diagnostics}
        return {
            "status": "ok",
            "text": f"Average = {filtered_numeric.mean():.10g} (column used: `{col}`)",
            "data": filtered.head(200),          # ← shows rows used in average
            "intent": intent,
            "diagnostics": diagnostics,
        }
    if agg == "sum":
        if filtered_numeric.empty:
            return {"status": "ok", "text": "No matching rows for this condition.", "intent": intent, "diagnostics": diagnostics}
        return {
            "status": "ok",
            "text": f"Sum = {filtered_numeric.sum():.10g} (column used: `{col}`)",
            "data": filtered.head(200),          # ← shows rows summed
            "intent": intent,
            "diagnostics": diagnostics,
        }
    if agg == "max":
        if filtered_numeric.empty:
            return {"status": "ok", "text": "No matching rows for this condition.", "intent": intent, "diagnostics": diagnostics}
        return {
            "status": "ok",
            "text": f"Maximum = {filtered_numeric.max():.10g} (column used: `{col}`)",
            "data": filtered.head(200),          # ← shows rows considered
            "intent": intent,
            "diagnostics": diagnostics,
        }
    if agg == "min":
        if filtered_numeric.empty:
            return {"status": "ok", "text": "No matching rows for this condition.", "intent": intent, "diagnostics": diagnostics}
        return {
            "status": "ok",
            "text": f"Minimum = {filtered_numeric.min():.10g} (column used: `{col}`)",
            "data": filtered.head(200),          # ← shows rows considered
            "intent": intent,
            "diagnostics": diagnostics,
        }
    if agg == "list":
        return {
            "status": "ok",
            "text": f"Showing {len(filtered)} matching rows (column used: `{col}`).",
            "data": filtered.head(200),
            "intent": intent,
            "diagnostics": diagnostics,
        }

    if comp is not None:
        return {
            "status": "ok",
            "text": f"Found {len(filtered)} rows matching your condition (column used: `{col}`).",
            "data": filtered.head(200),
            "intent": intent,
            "diagnostics": diagnostics,
        }
    return {
        "status": "needs_clarification",
        "text": (
            "I could not detect an exact operation. Use words like count/average/sum/max/min "
            "with a condition, or choose a column explicitly."
        ),
        "intent": intent,
        "diagnostics": diagnostics,
    }


def ask_sheet_question(df: pd.DataFrame, question: str) -> str:
    llm = get_llm(temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a spreadsheet analyst. Use only the provided table context. "
                "If uncertain or missing, clearly say so.",
            ),
            ("human", "Question: {question}\n\nSpreadsheet context:\n{context}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question, "context": dataframe_context(df)})


# ── Work Hours helpers ────────────────────────────────────────────────────────

def _parse_work_hours(val) -> Optional[timedelta]:
    """
    Parse a work-hours cell into a timedelta.
    Handles both HH:MM and HH:MM:SS formats (e.g. '9:57:00' or '09:14').
    Returns None for blanks, zeros, or un-parseable values.
    """
    try:
        val = str(val).strip()
        if not val or val.lower() in ["nan", "none", "-", ""]:
            return None
        parts = val.split(":")
        if len(parts) == 3:                          # HH:MM:SS
            h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
        elif len(parts) == 2:                        # HH:MM
            h, m, s = int(parts[0]), int(parts[1]), 0
        else:
            return None
        td = timedelta(hours=h, minutes=m, seconds=s)
        return td if td > timedelta(0) else None     # treat 0:00:00 as absent
    except Exception:
        return None


def _fmt_td(td: timedelta) -> str:
    """Format timedelta as H:MM:SS, correctly handling totals > 24 h."""
    total_secs = int(td.total_seconds())
    h, rem = divmod(abs(total_secs), 3600)
    m, s   = divmod(rem, 60)
    sign   = "-" if total_secs < 0 else ""
    return f"{sign}{h}:{m:02d}:{s:02d}"


def _is_present(row, sess1_col, sess2_col) -> bool:
    """
    A day is PRESENT if Session1 OR Session2 equals 'P'.
    Absent rows in this sheet show the word 'Absent' (red cells),
    so we check explicitly for 'P' and treat everything else as absent.
    """
    def _val(col):
        return str(row[col]).strip().upper() if col else ""
    return _val(sess1_col) == "P" or (sess2_col and _val(sess2_col) == "P")


def inject_employee_summary_rows(df: pd.DataFrame, shift_hours_per_day: float = 9.0):
    """
    Transforms the work-hours sheet by inserting a summary row directly
    after each employee's last day record, exactly like the sheet in the screenshot.

    The injected row contains:
      - Name / Employee No / Dept  : carried from the employee block
      - A "── SUMMARY ──" label    : placed in the Day column (or first text col)
      - Total Work Hours col       : actual hours worked (sum of present days)
      - Two extra columns appended :
            "Required Hours"   — present_days × shift_hours_per_day
            "Surplus / Deficit"— actual − required  (negative = shortage)

    All other cells in the summary row are left blank so it reads cleanly.

    Returns (transformed_df, summary_df, error_str).
      transformed_df : original rows + injected summary rows, in order
      summary_df     : one-row-per-employee overview table (for metrics display)
      error_str      : None on success, string on failure
    """

    def find_col(*keywords) -> Optional[str]:
        for col in df.columns:
            cl = col.lower().strip()
            if all(k in cl for k in keywords):
                return col
        return None

    # ── Column detection ──────────────────────────────────────────────────────
    name_col  = find_col("name")
    emp_col   = find_col("employee") or find_col("emp")
    dept_col  = find_col("department") or find_col("dept")
    day_col   = find_col("day")
    sess1_col = find_col("session1") or find_col("session", "1")
    sess2_col = find_col("session2") or find_col("session", "2")
    wh_col    = find_col("total", "work") or find_col("work", "hour")

    # Fallback: scan for A/P/Absent columns
    if not sess1_col or not sess2_col:
        ap_cols = []
        for col in df.columns:
            uniq = set(df[col].astype(str).str.strip().str.upper().unique()) - {"NAN", "", "NONE"}
            if uniq and uniq.issubset({"A", "P", "ABSENT", "PRESENT"}):
                ap_cols.append(col)
        if len(ap_cols) >= 2:
            sess1_col, sess2_col = ap_cols[0], ap_cols[1]
        elif len(ap_cols) == 1:
            sess1_col, sess2_col = ap_cols[0], None

    if not wh_col:
        wh_col = df.columns[-1]

    missing = [k for k, v in {
        "Name": name_col, "Work Hours": wh_col, "Session1 Status": sess1_col,
    }.items() if not v]
    if missing:
        return None, None, (
            f"Could not detect required columns: {missing}.\n"
            f"Detected columns: {list(df.columns)}"
        )

    # ── Add extra output columns if not already present ───────────────────────
    out_df = df.copy()
    for extra in ["Required Hours", "Surplus / Deficit"]:
        if extra not in out_df.columns:
            out_df[extra] = ""

    # ── Parse work hours once up front ────────────────────────────────────────
    out_df["_td"] = out_df[wh_col].apply(_parse_work_hours)

    # ── Drop existing injected summary rows (idempotent re-run) ──────────────
    label_mask = out_df[name_col].astype(str).str.contains("SUMMARY", case=False, na=False)
    out_df = out_df[~label_mask].copy()

    # ── Group by employee preserving original row order ───────────────────────
    # Use a stable group-order based on first appearance, not alphabetical sort
    seen_order: list = []
    seen_set:   set  = set()
    for val in out_df[name_col].astype(str):
        if val not in seen_set:
            seen_order.append(val)
            seen_set.add(val)

    shift_td  = timedelta(hours=shift_hours_per_day)
    pieces    = []          # list of DataFrames to concat in order
    summaries = []          # one dict per employee for the overview table

    for emp_name in seen_order:
        grp = out_df[out_df[name_col].astype(str) == emp_name].copy()

        # Present / absent classification
        present_mask = grp.apply(lambda r: _is_present(r, sess1_col, sess2_col), axis=1)
        present_grp  = grp[present_mask]
        present_days = int(present_mask.sum())
        absent_days  = int((~present_mask).sum())

        actual_td   = present_grp["_td"].dropna().sum()
        required_td = shift_td * present_days
        delta_td    = actual_td - required_td

        # ── Build the injected summary row ────────────────────────────────────
        summary_row = {col: "" for col in out_df.columns}   # blank slate
        summary_row[name_col]        = emp_name
        if emp_col:  summary_row[emp_col]  = grp[emp_col].iloc[0]
        if dept_col: summary_row[dept_col] = grp[dept_col].iloc[0]

        label_col = day_col if day_col else out_df.columns[2]
        summary_row[label_col]           = "── SUMMARY ──"
        summary_row[wh_col]              = _fmt_td(actual_td)
        summary_row["Required Hours"]    = _fmt_td(required_td)
        summary_row["Surplus / Deficit"] = _fmt_td(delta_td)
        summary_row["_td"]               = None              # not a real hours row

        pieces.append(grp)
        pieces.append(pd.DataFrame([summary_row]))

        summaries.append({
            "Employee":          emp_name,
            "Employee No":       grp[emp_col].iloc[0]  if emp_col  else "",
            "Department":        grp[dept_col].iloc[0] if dept_col else "",
            "Present Days":      present_days,
            "Absent Days":       absent_days,
            "Required Hours":    _fmt_td(required_td),
            "Actual Hours":      _fmt_td(actual_td),
            "Surplus / Deficit": _fmt_td(delta_td),
            "Status":            "✅ Met" if delta_td >= timedelta(0) else "⚠️ Short",
        })

    # ── Assemble final DataFrame ──────────────────────────────────────────────
    transformed = pd.concat(pieces, ignore_index=True).drop(columns=["_td"])
    summary_df  = pd.DataFrame(summaries)

    return transformed, summary_df, None


# ── Streamlit UI ──────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="RAG + Spreadsheet Copilot", layout="wide")
    st.title("RAG + Spreadsheet Copilot")
    st.caption("Upload a PDF for RAG, and upload a spreadsheet for interactive data operations.")

    if "sheet_df" not in st.session_state:
        st.session_state.sheet_df = None
    if "sheet_df_original" not in st.session_state:
        st.session_state.sheet_df_original = None
    if "sheet_file_name" not in st.session_state:
        st.session_state.sheet_file_name = None

    tab1, tab2 = st.tabs(["PDF RAG", "Spreadsheet Ops"])
    if not LLAMA_API_KEY:
        st.error("OPENROUTER_API_KEY is missing in your .env. Add it to use Llama-3 responses.")
        return

    # ── Tab 1 : PDF RAG ───────────────────────────────────────────────────────
    with tab1:
        st.subheader("PDF Question Answering")
        pdf = st.file_uploader("Upload a PDF", type=["pdf"], key="pdf_uploader")
        col_a, col_b = st.columns([1, 1])
        chunk_size    = col_a.number_input("Chunk size",    min_value=200,  max_value=4000, value=1000, step=100)
        chunk_overlap = col_b.number_input("Chunk overlap", min_value=0,    max_value=1000, value=150,  step=25)
        force_rebuild = st.checkbox("Force rebuild index", value=False)

        question = st.text_input("Ask a question about the PDF")

        if st.button("Run PDF RAG", type="primary"):
            if not pdf:
                st.warning("Please upload a PDF first.")
            elif not question.strip():
                st.warning("Please enter a question.")
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(pdf.getbuffer())
                    tmp_path = Path(tmp.name)
                try:
                    with st.spinner("Building/loading index and querying..."):
                        vectorstore = build_or_load_vectorstore(
                            tmp_path,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                            force_rebuild=force_rebuild,
                        )
                        chain  = get_rag_chain(vectorstore)
                        answer = chain.invoke(question.strip())
                    st.success("Answer ready")
                    st.write(answer)
                finally:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    # ── Tab 2 : Spreadsheet Ops ───────────────────────────────────────────────
    with tab2:
        st.subheader("Spreadsheet Upload and Operations")
        sheet_file = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx", "xls"], key="sheet_uploader")

        if sheet_file is not None and sheet_file.name != st.session_state.sheet_file_name:
            try:
                loaded = load_spreadsheet(sheet_file)
                st.session_state.sheet_df          = loaded.copy()
                st.session_state.sheet_df_original = loaded.copy()
                st.session_state.sheet_file_name   = sheet_file.name
                st.success(f"Loaded {sheet_file.name} with {len(st.session_state.sheet_df)} rows.")
            except Exception as exc:
                st.error(f"Failed to load file: {exc}")

        df = st.session_state.sheet_df
        if df is None:
            st.info("Upload a spreadsheet to begin.")
            return

        st.write("Preview")
        st.dataframe(df.head(50), use_container_width=True)

        # ── Manual operations ─────────────────────────────────────────────────
        st.markdown("### Operations")
        op = st.selectbox(
            "Choose operation",
            ["Filter rows", "Sort rows", "Group and aggregate", "Add computed column"],
        )

        working = df.copy()
        if op == "Filter rows":
            col  = st.selectbox("Column", list(working.columns), key="flt_col")
            mode = st.selectbox("Filter mode", ["contains", "equals"], key="flt_mode")
            val  = st.text_input("Value", key="flt_val")
            if st.button("Apply filter"):
                if mode == "contains":
                    working = working[working[col].astype(str).str.contains(val, case=False, na=False)]
                else:
                    working = working[working[col].astype(str) == val]
                st.session_state.sheet_df = working
                st.success(f"Filter applied. Rows now: {len(working)}")

        if op == "Sort rows":
            col = st.selectbox("Sort by", list(working.columns), key="srt_col")
            asc = st.checkbox("Ascending", value=True, key="srt_asc")
            if st.button("Apply sort"):
                working = working.sort_values(by=col, ascending=asc)
                st.session_state.sheet_df = working
                st.success("Sort applied.")

        if op == "Group and aggregate":
            group_col   = st.selectbox("Group column", list(working.columns), key="grp_col")
            numeric_cols = [c for c in working.columns if pd.api.types.is_numeric_dtype(working[c])]
            if not numeric_cols:
                st.warning("No numeric columns available for aggregation.")
            else:
                value_col = st.selectbox("Value column", numeric_cols, key="grp_val_col")
                agg       = st.selectbox("Aggregation", ["sum", "mean", "min", "max", "count"], key="grp_agg")
                if st.button("Run aggregation"):
                    result = working.groupby(group_col, dropna=False)[value_col].agg(agg).reset_index()
                    st.write("Aggregation result")
                    st.dataframe(result, use_container_width=True)

        if op == "Add computed column":
            new_col = st.text_input("New column name", key="cmp_col")
            expr    = st.text_input("Expression (pandas.eval syntax, e.g. revenue - cost)", key="cmp_expr")
            if st.button("Create column"):
                try:
                    working[new_col] = working.eval(expr)
                    st.session_state.sheet_df = working
                    st.success(f"Created column: {new_col}")
                except Exception as exc:
                    st.error(f"Could not compute column: {exc}")

        # ── Natural-language Q&A ──────────────────────────────────────────────
        st.markdown("### Ask questions about the spreadsheet")
        numeric_candidates = [
            c for c in st.session_state.sheet_df.columns
            if _to_numeric_series(st.session_state.sheet_df[c]).notna().any()
        ]
        if numeric_candidates:
            forced_col = st.selectbox(
                "Numeric column for calculations (recommended for accuracy)",
                options=["Auto-detect"] + [str(c) for c in numeric_candidates],
                key="calc_forced_col",
            )
            forced_col_value = None if forced_col == "Auto-detect" else forced_col
        else:
            forced_col_value = None
            st.warning("No numeric-like columns detected. Numeric operations may fail.")

        sq = st.text_input("Question", key="sheet_question")
        if st.button("Ask spreadsheet"):
            if not sq.strip():
                st.warning("Enter a question first.")
            else:
                with st.spinner("Analyzing spreadsheet..."):
                    op_result = run_nl_sheet_operation(
                        st.session_state.sheet_df,
                        sq.strip(),
                        forced_column=forced_col_value,
                    )
                st.write("Parsed intent:", op_result.get("intent"))
                if op_result.get("diagnostics"):
                    st.caption(op_result["diagnostics"])

                if op_result["status"] == "ok":
                    st.success("Operation executed on spreadsheet data.")
                    st.write(op_result["text"])
                    if "data" in op_result:
                        st.dataframe(op_result["data"], use_container_width=True)
                elif op_result["status"] == "needs_clarification":
                    st.warning(op_result["text"])
                    st.info("Tip: Example query: `count where % > 90`")
                else:
                    st.error(op_result["text"])
                    st.info("Select the correct numeric column and retry.")

        # ── Net Work Hours — inject summary rows ──────────────────────────────
        st.markdown("### Net Work Hours Completion Report")
        st.caption(
            "Adds a **── SUMMARY ──** row after each employee's records showing "
            "actual hours worked, required hours, and surplus/deficit. "
            "The modified sheet is saved in session and can be downloaded."
        )
        shift_hours = st.number_input(
            "Shift hours per present day",
            min_value=1.0, max_value=24.0, value=9.0, step=0.5,
            key="shift_hours",
            help="Required Hours = present_days × this value",
        )
        if st.button("Inject summary rows & compute report"):
            with st.spinner("Processing..."):
                transformed, summary, err = inject_employee_summary_rows(
                    st.session_state.sheet_df,
                    shift_hours_per_day=float(shift_hours),
                )
            if err:
                st.error(err)
            elif transformed is None or summary is None:
                st.warning("No employee rows found. Check that Session columns contain 'P'.")
            else:
                # Save transformed sheet back into session so download works
                st.session_state.sheet_df = transformed
                st.success(f"Done — {len(summary)} employee(s) processed, summary rows injected.")

                # ── Transformed sheet preview ─────────────────────────────────
                st.markdown("#### Modified Sheet (with injected summary rows)")

                # Arrow serialization fix: mixed numeric+empty-string columns
                # (e.g. SNO has numbers in data rows and "" in summary rows)
                display_df = transformed.copy()
                for c in display_df.columns:
                    if display_df[c].apply(type).nunique() > 1 or display_df[c].dtype == object:
                        display_df[c] = display_df[c].astype(str).replace("nan", "")

                def _highlight_summary(row):
                    # Bold yellow background for summary rows
                    if "SUMMARY" in str(row.iloc[0]) or "SUMMARY" in str(row.get("Day", "")):
                        return ["background-color: #fff3cd; font-weight: bold"] * len(row)
                    return [""] * len(row)

                # Find which column has the SUMMARY label to highlight correctly
                summary_label_col = None
                for c in transformed.columns:
                    if transformed[c].astype(str).str.contains("SUMMARY", na=False).any():
                        summary_label_col = c
                        break

                def _highlight_rows(row):
                    if summary_label_col and "SUMMARY" in str(row.get(summary_label_col, "")):
                        return ["background-color: #fff3cd; font-weight: bold"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    display_df.style.apply(_highlight_rows, axis=1),
                    use_container_width=True,
                )

                # ── Per-employee overview table ───────────────────────────────
                st.markdown("#### Per-Employee Overview")

                def _highlight_status(row):
                    colour = "#d4edda" if row["Status"] == "✅ Met" else "#f8d7da"
                    return [f"background-color: {colour}"] * len(row)

                st.dataframe(
                    summary.style.apply(_highlight_status, axis=1),
                    use_container_width=True,
                )

                # ── Org-wide metrics ──────────────────────────────────────────
                st.markdown("**Totals across all employees**")

                def _sum_col(col_name):
                    total = timedelta(0)
                    for v in summary[col_name]:
                        try:
                            sign = -1 if str(v).startswith("-") else 1
                            parts = str(v).lstrip("-").split(":")
                            td = timedelta(
                                hours=int(parts[0]),
                                minutes=int(parts[1]),
                                seconds=int(parts[2]) if len(parts) == 3 else 0,
                            )
                            total += sign * td
                        except Exception:
                            pass
                    return _fmt_td(total)

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Required",       _sum_col("Required Hours"))
                c2.metric("Total Actual Worked",  _sum_col("Actual Hours"))
                c3.metric("Net Surplus / Deficit", _sum_col("Surplus / Deficit"))

                # ── Downloads ─────────────────────────────────────────────────
                def _to_excel_bytes(df: pd.DataFrame) -> bytes:
                    from io import BytesIO
                    from openpyxl.styles import PatternFill, Font
                    buf = BytesIO()
                    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                        df.to_excel(writer, index=False, sheet_name="Work Hours")
                        ws = writer.sheets["Work Hours"]
                        # Auto-fit column widths
                        for col_cells in ws.columns:
                            max_len = max(len(str(cell.value or "")) for cell in col_cells)
                            ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 40)
                        # Highlight summary rows
                        orange_fill = PatternFill("solid", fgColor="E65C00")
                        white_font  = Font(color="FFFFFF", bold=True)
                        for row in ws.iter_rows(min_row=2):
                            if "SUMMARY" in str(row[0].value or ""):
                                for cell in row:
                                    cell.fill = orange_fill
                                    cell.font = white_font
                    return buf.getvalue()

                col_dl1, col_dl2, col_dl3 = st.columns(3)
                col_dl1.download_button(
                    "Download modified sheet as CSV",
                    transformed.to_csv(index=False).encode("utf-8"),
                    file_name="work_hours_with_summaries.csv",
                    mime="text/csv",
                )
                col_dl2.download_button(
                    "Download modified sheet as Excel",
                    _to_excel_bytes(transformed),
                    file_name="work_hours_with_summaries.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                col_dl3.download_button(
                    "Download overview report as CSV",
                    summary.to_csv(index=False).encode("utf-8"),
                    file_name="work_hours_overview.csv",
                    mime="text/csv",
                )

        # ── Utilities ─────────────────────────────────────────────────────────
        st.markdown("### Utilities")
        if st.button("Reset to original upload"):
            if st.session_state.sheet_df_original is not None:
                st.session_state.sheet_df = st.session_state.sheet_df_original.copy()
                st.success("Spreadsheet reset to original uploaded data.")
            else:
                st.warning("No original spreadsheet in memory to reset.")

        csv_data = st.session_state.sheet_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download current sheet as CSV",
            csv_data,
            file_name="sheet_result.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()