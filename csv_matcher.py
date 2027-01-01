"""CSV Import, Auto-Detection, Matching, and Recalculation Module.

Supports:
1. Auto-detecting and parsing both:
   - PSA raw wide-format CSV files (e.g. title rows + Geolocation, Commodity, 2020 January, ...)
   - Clean long-format CSV files (e.g. Geolocation, Commodity, Period, Retail Price)
2. Matching uploaded records against the existing dataset by Commodity (name, PSA label,
   or conservative similarity matching with user override support) and monthly Period.
3. Producing a non-destructive compare/audit report (Exact Match, Price Difference,
   New Record - New Period, New Record - New Commodity, Existing Only - Missing in Upload).
4. Optional merging into session memory or permanent project CSVs with automatic backup
   and one-click restore, plus dynamic recalculation of indicators and priority rankings.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

# Canonical project CSV filenames
PRICES_FILE = Path("food_commodity_prices_clean.csv")
INDICATORS_FILE = Path("commodity_indicators.csv")
PRIORITIES_FILE = Path("commodity_priority_results.csv")
BACKUP_DIR = Path("backup_original_data")

STANDARD_PRICE_COLUMNS = [
    "Geolocation",
    "Commodity",
    "PSA Commodity Label",
    "Period",
    "Retail Price",
    "Source File",
]

# Accepted header aliases for clean long-format CSVs (lowercased)
COMMODITY_COL_ALIASES = {
    "commodity",
    "commodity name",
    "food commodity",
    "item",
    "product",
    "product name",
}
PSA_LABEL_COL_ALIASES = {
    "psa commodity label",
    "psa label",
    "original commodity",
    "source commodity",
}
PERIOD_COL_ALIASES = {
    "period",
    "date",
    "month",
    "period date",
    "year_month",
    "year-month",
    "month_year",
    "month-year",
    "time",
}
YEAR_COL_ALIASES = {"year"}
MONTH_COL_ALIASES = {"month", "month name", "month_name"}
PRICE_COL_ALIASES = {
    "retail price",
    "price",
    "retail_price",
    "wholesale price",
    "average price",
    "avg price",
    "unit price",
    "amount",
    "value",
}
GEO_COL_ALIASES = {
    "geolocation",
    "location",
    "region",
    "area",
    "province",
    "geography",
}
SOURCE_COL_ALIASES = {"source file", "source", "source_file", "filename"}

# Explicit period formats tried in order before general fallback
PERIOD_FORMATS = (
    "%Y %B",
    "%Y %b",
    "%B %Y",
    "%b %Y",
    "%Y %m",
    "%m %Y",
    "%Y-%m-%d",
    "%Y-%m",
    "%Y/%m/%d",
    "%Y/%m",
    "%m/%d/%Y",
    "%m/%Y",
    "%d-%b-%Y",
    "%b-%Y",
    "%B-%Y",
    "%b-%y",
    "%b %y",
)

# Words that carry low distinguishing value when fuzzy-matching PSA commodity labels
GENERIC_TOKENS = {
    "fresh",
    "kg",
    "1",
    "per",
    "medium",
    "fruit",
    "fish",
    "meat",
    "vegetable",
    "vegetables",
    "agricultural",
    "commodity",
}

# Mutually exclusive qualifier pairs to prevent false fuzzy matches
CONFLICTING_QUALIFIER_GROUPS = [
    {"red", "white", "yellow", "green"},
    {"ripe", "unripe", "green"},
    {"well", "regular", "special", "premium"},
    {"pork", "beef", "chicken", "fish", "bangus", "tamban", "galunggong", "tilapia"},
    {"chop", "liempo", "kasim", "pigue", "belly", "loin", "ribs"},
    {"bones", "pure", "brisket", "rump", "sirloin", "lean"},
    {"onion", "garlic", "tomato", "ginger", "potato", "carrot", "cabbage"},
]


@dataclass
class ParseResult:
    """Result returned after parsing a single uploaded CSV file."""

    filename: str
    detected_format: str
    records: pd.DataFrame
    total_rows_parsed: int
    missing_or_blank_skipped: int = 0
    invalid_rows_skipped: int = 0
    duplicate_keys_in_upload: int = 0
    warnings: List[str] = field(default_factory=list)


@dataclass
class MatchSummary:
    """Structured results of comparing uploaded CSV records against existing data."""

    comparison_df: pd.DataFrame
    commodity_mapping_df: pd.DataFrame
    mapped_upload_df: pd.DataFrame
    uploaded_records: int
    matched_records: int
    exact_matches: int
    price_differences: int
    new_period_records: int
    new_commodity_records: int
    existing_only_records: int
    match_rate_pct: float
    exact_agreement_pct: float
    mean_abs_diff: Optional[float]
    max_abs_diff: Optional[float]


# -------------------------------------------------------------------------
# PARSING HELPERS
# -------------------------------------------------------------------------


def _decode_csv_bytes(raw_bytes: bytes) -> str:
    """Decode CSV bytes safely across UTF-8 BOM, UTF-8, and Windows-1252."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def _parse_single_period(value: object) -> Optional[pd.Timestamp]:
    """Parse a single date/period string and normalize it to month start (YYYY-MM-01)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none", "null", ".", "..", "-"}:
        return None

    # Normalize repeated internal whitespace
    text = re.sub(r"\s+", " ", text)

    for fmt in PERIOD_FORMATS:
        try:
            parsed = pd.to_datetime(text, format=fmt)
            if pd.notna(parsed):
                return pd.Timestamp(year=parsed.year, month=parsed.month, day=1)
        except (ValueError, TypeError):
            continue

    # Reject pure plain numbers like "123.45" or "2020" so we don't misparse numeric columns
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return None

    try:
        parsed = pd.to_datetime(text, errors="coerce")
        if pd.notna(parsed) and 1990 <= parsed.year <= 2100:
            return pd.Timestamp(year=parsed.year, month=parsed.month, day=1)
    except (ValueError, TypeError):
        return None

    return None


def _parse_price(value: object) -> Tuple[Optional[float], str]:
    """Parse a retail price cell.

    Returns (float_value_or_None, status) where status is one of:
    'valid', 'missing', 'invalid'.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, "missing"

    text = str(value).strip()
    if text == "" or text.lower() in {".", "..", "...", "-", "--", "n/a", "na", "nan", "null", "none"}:
        return None, "missing"

    # Remove common currency formatting (₱, PHP, commas, spaces)
    cleaned = re.sub(r"(?i)(php|₱|\s|,)", "", text)
    try:
        num = float(cleaned)
    except ValueError:
        return None, "invalid"

    if pd.isna(num):
        return None, "missing"

    return num, "valid"


def _normalize_header(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _detect_wide_header_row(rows: List[List[str]]) -> Optional[Tuple[int, Dict[int, pd.Timestamp], int, Optional[int]]]:
    """Scan top rows to detect a PSA wide-format header row.

    Returns (header_row_idx, period_col_map, commodity_col_idx, geo_col_idx) or None.
    """
    scan_limit = min(len(rows), 15)
    for row_idx in range(scan_limit):
        row = rows[row_idx]
        if len(row) < 3:
            continue

        norm_cells = [_normalize_header(c) for c in row]
        period_cols: Dict[int, pd.Timestamp] = {}
        for col_idx, raw_cell in enumerate(row):
            parsed_period = _parse_single_period(raw_cell)
            if parsed_period is not None:
                period_cols[col_idx] = parsed_period

        # A wide format must have at least 2 date/month columns (or 1 date column + explicit Commodity header)
        commodity_idx = None
        geo_idx = None
        for col_idx, norm in enumerate(norm_cells):
            if col_idx in period_cols:
                continue
            if commodity_idx is None and norm in COMMODITY_COL_ALIASES:
                commodity_idx = col_idx
            elif geo_idx is None and norm in GEO_COL_ALIASES:
                geo_idx = col_idx

        if commodity_idx is not None and len(period_cols) >= 1:
            return row_idx, period_cols, commodity_idx, geo_idx

        # Even if commodity header is unnamed/custom, if there are >= 3 month columns treat col 1 (or 0) as commodity
        if len(period_cols) >= 3:
            non_period_cols = [i for i in range(len(row)) if i not in period_cols]
            if len(non_period_cols) >= 2:
                geo_idx = non_period_cols[0]
                commodity_idx = non_period_cols[1]
                return row_idx, period_cols, commodity_idx, geo_idx
            if len(non_period_cols) == 1:
                commodity_idx = non_period_cols[0]
                return row_idx, period_cols, commodity_idx, None

    return None


def _detect_long_header_row(rows: List[List[str]]) -> Optional[Tuple[int, Dict[str, int]]]:
    """Scan top rows to detect a clean long-format table header.

    Returns (header_row_idx, column_indices_dict) or None.
    """
    scan_limit = min(len(rows), 10)
    for row_idx in range(scan_limit):
        row = rows[row_idx]
        if len(row) < 3:
            continue

        norm_cells = [_normalize_header(c) for c in row]
        col_map: Dict[str, int] = {}

        for idx, norm in enumerate(norm_cells):
            if "commodity" not in col_map and norm in COMMODITY_COL_ALIASES:
                col_map["commodity"] = idx
            elif "psa_label" not in col_map and norm in PSA_LABEL_COL_ALIASES:
                col_map["psa_label"] = idx
            elif "period" not in col_map and norm in PERIOD_COL_ALIASES:
                col_map["period"] = idx
            elif "year" not in col_map and norm in YEAR_COL_ALIASES:
                col_map["year"] = idx
            elif "price" not in col_map and norm in PRICE_COL_ALIASES:
                col_map["price"] = idx
            elif "geo" not in col_map and norm in GEO_COL_ALIASES:
                col_map["geo"] = idx
            elif "source" not in col_map and norm in SOURCE_COL_ALIASES:
                col_map["source"] = idx

        # Handle separate Year + Month columns when Period is absent (or Month was captured as period)
        if "year" in col_map:
            for idx, norm in enumerate(norm_cells):
                if norm in MONTH_COL_ALIASES and idx != col_map.get("year"):
                    col_map["month"] = idx
                    if col_map.get("period") == idx:
                        del col_map["period"]
                    break

        has_commodity = "commodity" in col_map or "psa_label" in col_map
        has_time = "period" in col_map or ("year" in col_map and "month" in col_map)
        has_price = "price" in col_map

        if has_commodity and has_time and has_price:
            return row_idx, col_map

    return None


def _clean_geolocation(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Philippines"
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return "Philippines"
    return text.title()


def parse_uploaded_csv(raw_bytes: bytes, filename: str) -> ParseResult:
    """Auto-detect and parse either PSA wide-format or clean long-format CSV bytes."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError(f"'{filename}' is empty.")

    text = _decode_csv_bytes(raw_bytes)
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader]

    if not rows:
        raise ValueError(f"'{filename}' contains no readable CSV rows.")

    # Check long format vs wide format.
    # Prefer wide format when >= 2 period columns exist in header; otherwise check long format first.
    wide_info = _detect_wide_header_row(rows)
    long_info = _detect_long_header_row(rows)

    use_wide = False
    if wide_info is not None and long_info is None:
        use_wide = True
    elif wide_info is not None and long_info is not None:
        # Wide format has multiple date columns; long format has an explicit price column
        use_wide = len(wide_info[1]) >= 2

    records: List[Dict[str, object]] = []
    missing_skipped = 0
    invalid_skipped = 0
    warnings: List[str] = []

    if use_wide and wide_info is not None:
        header_idx, period_cols, commodity_idx, geo_idx = wide_info
        detected_format = "PSA Raw Wide Format"

        for row in rows[header_idx + 1 :]:
            if not row or all(str(cell).strip() == "" for cell in row):
                continue

            raw_commodity = row[commodity_idx].strip() if commodity_idx < len(row) else ""
            if not raw_commodity or raw_commodity.lower().startswith(("note:", "source:", "footnotes", "*")):
                continue

            raw_geo = row[geo_idx].strip() if (geo_idx is not None and geo_idx < len(row)) else "Philippines"
            geo = _clean_geolocation(raw_geo)

            row_has_any_valid_price = False
            row_missing = 0
            row_invalid = 0
            row_entries: List[Dict[str, object]] = []

            for col_idx, period_ts in period_cols.items():
                cell_val = row[col_idx] if col_idx < len(row) else ""
                price, status = _parse_price(cell_val)
                if status == "missing":
                    row_missing += 1
                    continue
                if status == "invalid":
                    row_invalid += 1
                    continue
                if price is not None and price <= 0:
                    row_invalid += 1
                    continue

                row_has_any_valid_price = True
                row_entries.append(
                    {
                        "Geolocation": geo,
                        "Uploaded Commodity": raw_commodity,
                        "PSA Commodity Label": raw_commodity,
                        "Period": period_ts,
                        "Retail Price": float(price),
                        "Source File": filename,
                    }
                )

            if row_has_any_valid_price:
                records.extend(row_entries)
                missing_skipped += row_missing
                invalid_skipped += row_invalid

    elif long_info is not None:
        header_idx, col_map = long_info
        detected_format = "Clean Long Table Format"

        comm_idx = col_map.get("commodity", col_map.get("psa_label"))
        psa_idx = col_map.get("psa_label")
        period_idx = col_map.get("period")
        year_idx = col_map.get("year")
        month_idx = col_map.get("month")
        price_idx = col_map["price"]
        geo_idx = col_map.get("geo")
        source_idx = col_map.get("source")

        for row in rows[header_idx + 1 :]:
            if not row or all(str(cell).strip() == "" for cell in row):
                continue

            raw_comm = row[comm_idx].strip() if (comm_idx is not None and comm_idx < len(row)) else ""
            raw_psa = row[psa_idx].strip() if (psa_idx is not None and psa_idx < len(row)) else raw_comm
            if not raw_comm:
                if raw_psa:
                    raw_comm = raw_psa
                else:
                    invalid_skipped += 1
                    continue

            if period_idx is not None:
                raw_period = row[period_idx] if period_idx < len(row) else ""
                period_ts = _parse_single_period(raw_period)
            else:
                raw_year = row[year_idx].strip() if (year_idx is not None and year_idx < len(row)) else ""
                raw_month = row[month_idx].strip() if (month_idx is not None and month_idx < len(row)) else ""
                period_ts = _parse_single_period(f"{raw_year} {raw_month}")

            if period_ts is None:
                invalid_skipped += 1
                continue

            raw_price = row[price_idx] if price_idx < len(row) else ""
            price, status = _parse_price(raw_price)
            if status == "missing":
                missing_skipped += 1
                continue
            if status == "invalid" or (price is not None and price <= 0):
                invalid_skipped += 1
                continue

            raw_geo = row[geo_idx] if (geo_idx is not None and geo_idx < len(row)) else "Philippines"
            raw_source = (
                row[source_idx].strip()
                if (source_idx is not None and source_idx < len(row) and row[source_idx].strip())
                else filename
            )

            records.append(
                {
                    "Geolocation": _clean_geolocation(raw_geo),
                    "Uploaded Commodity": raw_comm,
                    "PSA Commodity Label": raw_psa or raw_comm,
                    "Period": period_ts,
                    "Retail Price": float(price),
                    "Source File": raw_source,
                }
            )
    else:
        raise ValueError(
            f"Could not detect a supported format in '{filename}'. "
            "Expected either a PSA wide-format CSV (Geolocation, Commodity, 2020 January, ...) "
            "or a clean table CSV with Commodity, Period/Date, and Retail Price columns."
        )

    if not records:
        raise ValueError(
            f"'{filename}' was recognized as {detected_format}, "
            "but no valid positive numeric price records were found."
        )

    df = pd.DataFrame(records)
    df["Period"] = pd.to_datetime(df["Period"])

    # Deduplicate within the same uploaded file on (Uploaded Commodity, Period)
    dup_mask = df.duplicated(subset=["Uploaded Commodity", "Period"], keep="last")
    duplicate_keys = int(dup_mask.sum())
    if duplicate_keys > 0:
        warnings.append(
            f"Found {duplicate_keys} duplicate commodity-month row(s) in '{filename}'; kept the last entry for each."
        )
        df = df[~dup_mask].reset_index(drop=True)

    if missing_skipped > 0:
        warnings.append(
            f"Skipped {missing_skipped} missing/unavailable price cell(s) (e.g., '.', '..', or blank) without inventing values."
        )
    if invalid_skipped > 0:
        warnings.append(
            f"Skipped {invalid_skipped} invalid or non-positive row(s)/price cell(s)."
        )

    df = df.sort_values(["Uploaded Commodity", "Period"]).reset_index(drop=True)

    return ParseResult(
        filename=filename,
        detected_format=detected_format,
        records=df,
        total_rows_parsed=len(df),
        missing_or_blank_skipped=missing_skipped,
        invalid_rows_skipped=invalid_skipped,
        duplicate_keys_in_upload=duplicate_keys,
        warnings=warnings,
    )


# -------------------------------------------------------------------------
# COMMODITY NAME MATCHING
# -------------------------------------------------------------------------


def _norm_basic(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _norm_alnum(text: object) -> str:
    cleaned = _norm_basic(text)
    cleaned = re.sub(r"\b1\s*kg\b|\bper\s*kg\b|\bkg\b", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _meaningful_tokens(text: object) -> set:
    tokens = set(_norm_alnum(text).split())
    return {t for t in tokens if t and t not in GENERIC_TOKENS}


def _has_conflicting_qualifiers(tokens_a: set, tokens_b: set) -> bool:
    for group in CONFLICTING_QUALIFIER_GROUPS:
        in_a = tokens_a & group
        in_b = tokens_b & group
        if in_a and in_b and not (in_a & in_b):
            return True
    return False


def format_new_commodity_display_name(raw_label: str) -> str:
    """Create a clean display name for a brand-new commodity not yet in the database."""
    text = re.sub(r"\s+", " ", str(raw_label).strip())
    if text.isupper():
        # Strip trailing ", 1 KG" unit suffix for cleaner display if present
        no_unit = re.sub(r",?\s*\b1\s*KG\b$", "", text, flags=re.IGNORECASE).strip(" ,-")
        return (no_unit or text).title()
    return text


def suggest_commodity_mappings(
    uploaded_df: pd.DataFrame,
    existing_df: pd.DataFrame,
) -> pd.DataFrame:
    """Match each distinct uploaded commodity label against existing dataset commodities.

    Returns a DataFrame with columns:
    ['Uploaded Commodity', 'Matched Commodity', 'Match Method', 'Confidence', 'Is New Commodity']
    """
    existing_pairs = (
        existing_df[["Commodity", "PSA Commodity Label"]]
        .dropna(subset=["Commodity"])
        .drop_duplicates()
    )

    name_lookup: Dict[str, str] = {}
    psa_lookup: Dict[str, str] = {}
    norm_lookup: Dict[str, str] = {}
    candidates: List[Tuple[str, str, set]] = []

    for _, row in existing_pairs.iterrows():
        canonical = str(row["Commodity"]).strip()
        psa_label = str(row["PSA Commodity Label"]).strip() if pd.notna(row["PSA Commodity Label"]) else ""

        name_lookup[_norm_basic(canonical)] = canonical
        norm_lookup[_norm_alnum(canonical)] = canonical
        candidates.append((canonical, _norm_alnum(canonical), _meaningful_tokens(canonical)))

        if psa_label:
            psa_lookup[_norm_basic(psa_label)] = canonical
            norm_lookup[_norm_alnum(psa_label)] = canonical
            candidates.append((canonical, _norm_alnum(psa_label), _meaningful_tokens(psa_label)))

    # Also build lookup from uploaded PSA Commodity Label if present
    upload_pairs = uploaded_df[["Uploaded Commodity", "PSA Commodity Label"]].drop_duplicates(
        subset=["Uploaded Commodity"]
    )

    mapping_rows = []
    for _, row in upload_pairs.iterrows():
        up_comm = str(row["Uploaded Commodity"]).strip()
        up_psa = str(row["PSA Commodity Label"]).strip() if pd.notna(row["PSA Commodity Label"]) else up_comm

        up_comm_basic = _norm_basic(up_comm)
        up_psa_basic = _norm_basic(up_psa)
        up_comm_alnum = _norm_alnum(up_comm)
        up_psa_alnum = _norm_alnum(up_psa)

        matched_name = None
        match_method = "New Commodity"
        confidence = 0.0

        # Tier 1: Exact Commodity Name
        if up_comm_basic in name_lookup:
            matched_name = name_lookup[up_comm_basic]
            match_method = "Exact Commodity Name"
            confidence = 100.0
        # Tier 2: Exact PSA Commodity Label
        elif up_comm_basic in psa_lookup:
            matched_name = psa_lookup[up_comm_basic]
            match_method = "Exact PSA Label"
            confidence = 100.0
        elif up_psa_basic in psa_lookup:
            matched_name = psa_lookup[up_psa_basic]
            match_method = "Exact PSA Label"
            confidence = 100.0
        # Tier 3: Normalized text match (ignoring punctuation / '1 KG')
        elif up_comm_alnum in norm_lookup:
            matched_name = norm_lookup[up_comm_alnum]
            match_method = "Normalized Name Match"
            confidence = 96.0
        elif up_psa_alnum in norm_lookup:
            matched_name = norm_lookup[up_psa_alnum]
            match_method = "Normalized PSA Match"
            confidence = 96.0
        else:
            # Tier 4: Conservative similarity match (avoiding false cross-matches)
            up_tokens = _meaningful_tokens(up_comm) | _meaningful_tokens(up_psa)
            best_score = 0.0
            best_canonical = None

            for canonical, cand_alnum, cand_tokens in candidates:
                if _has_conflicting_qualifiers(up_tokens, cand_tokens):
                    continue

                seq_ratio = SequenceMatcher(None, up_comm_alnum, cand_alnum).ratio()
                token_overlap = (
                    len(up_tokens & cand_tokens) / max(len(up_tokens | cand_tokens), 1)
                    if up_tokens and cand_tokens
                    else 0.0
                )
                # Subset match when upload is concise (e.g., "Bangus" -> "Bangus (Milkfish)")
                subset_bonus = 0.0
                if up_tokens and cand_tokens and (up_tokens <= cand_tokens or cand_tokens <= up_tokens):
                    shared = len(up_tokens & cand_tokens)
                    if shared >= 1 and min(len(up_tokens), len(cand_tokens)) >= 1:
                        subset_bonus = 0.88 if shared >= 1 and len(up_tokens) == shared else 0.0

                score = max(seq_ratio, (seq_ratio * 0.6 + token_overlap * 0.4), subset_bonus)
                if score > best_score:
                    best_score = score
                    best_canonical = canonical

            if best_canonical is not None and best_score >= 0.85:
                matched_name = best_canonical
                match_method = "Suggested Match (Fuzzy)"
                confidence = round(best_score * 100.0, 1)

        if matched_name is not None:
            mapping_rows.append(
                {
                    "Uploaded Commodity": up_comm,
                    "Matched Commodity": matched_name,
                    "Match Method": match_method,
                    "Confidence": confidence,
                    "Is New Commodity": False,
                }
            )
        else:
            mapping_rows.append(
                {
                    "Uploaded Commodity": up_comm,
                    "Matched Commodity": format_new_commodity_display_name(up_comm),
                    "Match Method": "New Commodity",
                    "Confidence": 0.0,
                    "Is New Commodity": True,
                }
            )

    return pd.DataFrame(mapping_rows)


# -------------------------------------------------------------------------
# DATASET COMPARISON & AUDIT
# -------------------------------------------------------------------------


def compare_datasets(
    uploaded_df: pd.DataFrame,
    existing_df: pd.DataFrame,
    mapping_overrides: Optional[Dict[str, str]] = None,
    price_tolerance: float = 0.01,
) -> MatchSummary:
    """Compare uploaded CSV records against the existing dataset without modifying it.

    `mapping_overrides` optionally maps `Uploaded Commodity` -> target canonical `Commodity`
    (or `"__NEW__"` to keep as a new commodity).
    """
    existing = existing_df.copy()
    existing["Period"] = pd.to_datetime(existing["Period"]).dt.to_period("M").dt.to_timestamp()
    existing["Geolocation"] = existing["Geolocation"].astype(str).str.strip().str.title()
    existing["Retail Price"] = pd.to_numeric(existing["Retail Price"], errors="coerce")

    existing_commodities = set(existing["Commodity"].unique())

    mapping_df = suggest_commodity_mappings(uploaded_df, existing)

    if mapping_overrides:
        for idx, row in mapping_df.iterrows():
            up_label = row["Uploaded Commodity"]
            if up_label in mapping_overrides:
                target = mapping_overrides[up_label]
                if target == "__NEW__":
                    mapping_df.at[idx, "Matched Commodity"] = format_new_commodity_display_name(up_label)
                    mapping_df.at[idx, "Match Method"] = "Manual (New Commodity)"
                    mapping_df.at[idx, "Confidence"] = 0.0
                    mapping_df.at[idx, "Is New Commodity"] = True
                elif target in existing_commodities:
                    if target != row["Matched Commodity"] or row["Is New Commodity"]:
                        mapping_df.at[idx, "Matched Commodity"] = target
                        mapping_df.at[idx, "Match Method"] = "Manual Override"
                        mapping_df.at[idx, "Confidence"] = 100.0
                        mapping_df.at[idx, "Is New Commodity"] = False

    label_to_target = dict(zip(mapping_df["Uploaded Commodity"], mapping_df["Matched Commodity"]))
    label_to_method = dict(zip(mapping_df["Uploaded Commodity"], mapping_df["Match Method"]))
    label_to_is_new = dict(zip(mapping_df["Uploaded Commodity"], mapping_df["Is New Commodity"]))

    # Map uploaded dataframe to canonical Commodity names
    mapped_upload = uploaded_df.copy()
    mapped_upload["Period"] = pd.to_datetime(mapped_upload["Period"]).dt.to_period("M").dt.to_timestamp()
    mapped_upload["Commodity"] = mapped_upload["Uploaded Commodity"].map(label_to_target)
    mapped_upload["Match Method"] = mapped_upload["Uploaded Commodity"].map(label_to_method)
    mapped_upload["Is New Commodity"] = mapped_upload["Uploaded Commodity"].map(label_to_is_new)

    # Deduplicate if multiple uploaded files/aliases mapped to the same (Commodity, Period)
    mapped_upload = (
        mapped_upload.drop_duplicates(subset=["Commodity", "Period"], keep="last")
        .sort_values(["Commodity", "Period"])
        .reset_index(drop=True)
    )

    # Filter existing records to commodities touched by the upload so "Existing Only" is focused and meaningful
    touched_existing_commodities = set(mapped_upload["Commodity"].unique()) & existing_commodities
    existing_subset = existing[existing["Commodity"].isin(touched_existing_commodities)].copy()

    merged = pd.merge(
        mapped_upload[
            [
                "Commodity",
                "Uploaded Commodity",
                "PSA Commodity Label",
                "Geolocation",
                "Period",
                "Retail Price",
                "Source File",
                "Match Method",
                "Is New Commodity",
            ]
        ].rename(
            columns={
                "Geolocation": "Uploaded Geolocation",
                "Retail Price": "Uploaded Price",
                "Source File": "Uploaded Source",
            }
        ),
        existing_subset[
            ["Commodity", "Geolocation", "Period", "Retail Price", "Source File"]
        ].rename(
            columns={
                "Geolocation": "Existing Geolocation",
                "Retail Price": "Existing Price",
                "Source File": "Existing Source",
            }
        ),
        on=["Commodity", "Period"],
        how="outer",
        indicator=True,
    )

    statuses: List[str] = []
    diffs: List[Optional[float]] = []
    pct_diffs: List[Optional[float]] = []

    for _, row in merged.iterrows():
        merge_flag = row["_merge"]
        ex_price = row["Existing Price"]
        up_price = row["Uploaded Price"]

        if merge_flag == "both":
            diff = float(up_price) - float(ex_price)
            pct = (diff / float(ex_price) * 100.0) if float(ex_price) != 0 else None
            if abs(diff) <= price_tolerance:
                statuses.append("Exact Match")
                diffs.append(0.0)
                pct_diffs.append(0.0)
            else:
                statuses.append("Price Difference")
                diffs.append(round(diff, 2))
                pct_diffs.append(round(pct, 2) if pct is not None else None)
        elif merge_flag == "left_only":
            if bool(row["Is New Commodity"]):
                statuses.append("New Record (New Commodity)")
            else:
                statuses.append("New Record (New Period)")
            diffs.append(None)
            pct_diffs.append(None)
        else:
            statuses.append("Existing Only (Missing in Upload)")
            diffs.append(None)
            pct_diffs.append(None)

    merged["Match Status"] = statuses
    merged["Price Difference"] = diffs
    merged["Difference (%)"] = pct_diffs

    comparison_df = merged[
        [
            "Match Status",
            "Commodity",
            "Uploaded Commodity",
            "Match Method",
            "Period",
            "Existing Price",
            "Uploaded Price",
            "Price Difference",
            "Difference (%)",
            "Existing Geolocation",
            "Uploaded Geolocation",
            "Uploaded Source",
        ]
    ].sort_values(["Commodity", "Period"]).reset_index(drop=True)

    uploaded_count = len(mapped_upload)
    exact_count = int((comparison_df["Match Status"] == "Exact Match").sum())
    diff_count = int((comparison_df["Match Status"] == "Price Difference").sum())
    matched_count = exact_count + diff_count
    new_period_count = int((comparison_df["Match Status"] == "New Record (New Period)").sum())
    new_comm_count = int((comparison_df["Match Status"] == "New Record (New Commodity)").sum())
    existing_only_count = int((comparison_df["Match Status"] == "Existing Only (Missing in Upload)").sum())

    match_rate = (matched_count / uploaded_count * 100.0) if uploaded_count > 0 else 0.0
    exact_agreement = (exact_count / matched_count * 100.0) if matched_count > 0 else 0.0

    diff_rows = comparison_df[comparison_df["Match Status"] == "Price Difference"]["Price Difference"].dropna().abs()
    mean_abs_diff = round(float(diff_rows.mean()), 2) if not diff_rows.empty else None
    max_abs_diff = round(float(diff_rows.max()), 2) if not diff_rows.empty else None

    return MatchSummary(
        comparison_df=comparison_df,
        commodity_mapping_df=mapping_df,
        mapped_upload_df=mapped_upload,
        uploaded_records=uploaded_count,
        matched_records=matched_count,
        exact_matches=exact_count,
        price_differences=diff_count,
        new_period_records=new_period_count,
        new_commodity_records=new_comm_count,
        existing_only_records=existing_only_count,
        match_rate_pct=round(match_rate, 2),
        exact_agreement_pct=round(exact_agreement, 2),
        mean_abs_diff=mean_abs_diff,
        max_abs_diff=max_abs_diff,
    )


# -------------------------------------------------------------------------
# MERGING & DYNAMIC RECALCULATION
# -------------------------------------------------------------------------


def merge_datasets(
    existing_df: pd.DataFrame,
    mapped_upload_df: pd.DataFrame,
    strategy: str = "upsert",
) -> pd.DataFrame:
    """Merge mapped uploaded records into existing dataset and return a clean DataFrame.

    strategy:
      - 'upsert': update existing (Commodity, Period) records AND add new records.
      - 'add_only': keep existing prices untouched and only add new (Commodity, Period) records.
    """
    existing = existing_df.copy()
    existing["Period"] = pd.to_datetime(existing["Period"]).dt.to_period("M").dt.to_timestamp()
    existing["Geolocation"] = existing["Geolocation"].astype(str).str.strip().str.title()
    existing["Retail Price"] = pd.to_numeric(existing["Retail Price"], errors="coerce")

    # Preserve existing PSA Commodity Label for existing commodities when updating
    existing_psa_map = (
        existing.dropna(subset=["PSA Commodity Label"])
        .drop_duplicates(subset=["Commodity"])
        .set_index("Commodity")["PSA Commodity Label"]
        .to_dict()
    )

    upload_clean = pd.DataFrame(
        {
            "Geolocation": mapped_upload_df["Geolocation"].astype(str).str.strip().str.title(),
            "Commodity": mapped_upload_df["Commodity"].astype(str).str.strip(),
            "PSA Commodity Label": [
                existing_psa_map.get(comm, psa)
                for comm, psa in zip(mapped_upload_df["Commodity"], mapped_upload_df["PSA Commodity Label"])
            ],
            "Period": pd.to_datetime(mapped_upload_df["Period"]).dt.to_period("M").dt.to_timestamp(),
            "Retail Price": pd.to_numeric(mapped_upload_df["Retail Price"], errors="coerce"),
            "Source File": mapped_upload_df["Source File"].astype(str),
        }
    )

    if strategy == "add_only":
        # Existing rows first, keep='first' keeps original prices untouched
        combined = pd.concat([existing[STANDARD_PRICE_COLUMNS], upload_clean], ignore_index=True)
        combined = combined.drop_duplicates(subset=["Commodity", "Period"], keep="first")
    else:
        # Upsert: existing rows first, uploaded rows second, keep='last' updates matching keys
        combined = pd.concat([existing[STANDARD_PRICE_COLUMNS], upload_clean], ignore_index=True)
        combined = combined.drop_duplicates(subset=["Commodity", "Period"], keep="last")

    combined = combined.sort_values(["Commodity", "Period"]).reset_index(drop=True)
    return combined


def _normalize_0_100(series: pd.Series) -> pd.Series:
    minimum = series.min()
    maximum = series.max()
    if pd.isna(minimum) or pd.isna(maximum) or maximum == minimum:
        return pd.Series(0.0, index=series.index)
    return ((series - minimum) / (maximum - minimum)) * 100.0


def recalculate_indicators_and_priorities(
    prices_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Recalculate commodity indicators and monitoring priority scores from a prices DataFrame.

    Matches `calculate_indicators.py` and `calculate_priority.py` identically on the baseline
    dataset, while gracefully adapting when new periods or partial-history commodities are merged.

    Returns (indicators_df, priorities_df, comparison_period_note).
    """
    df = prices_df.copy()
    df["Period"] = pd.to_datetime(df["Period"]).dt.to_period("M").dt.to_timestamp()
    df["Geolocation"] = df["Geolocation"].astype(str).str.strip().str.title()
    df["Retail Price"] = pd.to_numeric(df["Retail Price"], errors="coerce")
    df = df.dropna(subset=["Commodity", "Period", "Retail Price"])

    # Determine common overlap window across commodities
    bounds = df.groupby("Commodity")["Period"].agg(["min", "max"])
    common_start = bounds["min"].max()
    common_end = bounds["max"].min()
    common_recent = common_end - pd.DateOffset(months=3)

    # Check if every commodity has exact observations at common_start, common_recent, common_end
    use_strict_common = False
    if pd.notna(common_start) and pd.notna(common_end) and common_start <= common_recent < common_end:
        all_have_common = True
        for _, grp in df.groupby("Commodity"):
            periods = set(grp["Period"])
            if not ({common_start, common_recent, common_end} <= periods):
                all_have_common = False
                break
        use_strict_common = all_have_common

    results = []
    if use_strict_common:
        start_col_name = f"{common_start.strftime('%B %Y')} Price"
        recent_col_name = f"{common_recent.strftime('%B %Y')} Price"
        end_col_name = f"{common_end.strftime('%B %Y')} Price"
        period_note = f"{common_start.strftime('%B %Y')} to {common_end.strftime('%B %Y')} (common period)"

        analysis = df[(df["Period"] >= common_start) & (df["Period"] <= common_end)].copy()
        for commodity, group in analysis.groupby("Commodity"):
            group = group.sort_values("Period")
            start_price = float(group.loc[group["Period"] == common_start, "Retail Price"].iloc[0])
            recent_price = float(group.loc[group["Period"] == common_recent, "Retail Price"].iloc[0])
            end_price = float(group.loc[group["Period"] == common_end, "Retail Price"].iloc[0])

            overall_change = ((end_price - start_price) / start_price) * 100.0 if start_price != 0 else 0.0
            recent_change = ((end_price - recent_price) / recent_price) * 100.0 if recent_price != 0 else 0.0
            mean_price = float(group["Retail Price"].mean())
            std_price = float(group["Retail Price"].std())
            cv = (std_price / mean_price) * 100.0 if (len(group) > 1 and mean_price != 0) else 0.0

            results.append(
                {
                    "Commodity": commodity,
                    start_col_name: round(start_price, 2),
                    recent_col_name: round(recent_price, 2),
                    end_col_name: round(end_price, 2),
                    "Overall Price Change (%)": round(overall_change, 2),
                    "Recent 3-Month Change (%)": round(recent_change, 2),
                    "Price Variability CV (%)": round(cv, 2),
                }
            )
    else:
        # Flexible fallback when a newly imported commodity has shorter/different date coverage
        period_note = "Available history per commodity (adaptive period due to differing date coverage)"
        for commodity, group in df.groupby("Commodity"):
            group = group.sort_values("Period")
            if len(group) < 2:
                continue

            start_price = float(group["Retail Price"].iloc[0])
            end_period = group["Period"].iloc[-1]
            end_price = float(group["Retail Price"].iloc[-1])

            target_recent = end_period - pd.DateOffset(months=3)
            recent_candidates = group[group["Period"] <= target_recent]
            if not recent_candidates.empty:
                recent_price = float(recent_candidates["Retail Price"].iloc[-1])
            else:
                recent_price = start_price

            overall_change = ((end_price - start_price) / start_price) * 100.0 if start_price != 0 else 0.0
            recent_change = ((end_price - recent_price) / recent_price) * 100.0 if recent_price != 0 else 0.0
            mean_price = float(group["Retail Price"].mean())
            std_price = float(group["Retail Price"].std())
            cv = (std_price / mean_price) * 100.0 if (len(group) > 1 and mean_price != 0) else 0.0

            results.append(
                {
                    "Commodity": commodity,
                    "Start Price": round(start_price, 2),
                    "Recent 3-Month Base Price": round(recent_price, 2),
                    "Latest Price": round(end_price, 2),
                    "Overall Price Change (%)": round(overall_change, 2),
                    "Recent 3-Month Change (%)": round(recent_change, 2),
                    "Price Variability CV (%)": round(cv, 2),
                }
            )

    indicators = pd.DataFrame(results)
    if indicators.empty:
        return indicators, pd.DataFrame(), period_note

    indicators = indicators.sort_values("Overall Price Change (%)", ascending=False).reset_index(drop=True)

    # Calculate monitoring priority scores (mirrors calculate_priority.py)
    priorities = indicators.copy()
    priorities["Overall Increase Score"] = _normalize_0_100(priorities["Overall Price Change (%)"].clip(lower=0))
    priorities["Recent Increase Score"] = _normalize_0_100(priorities["Recent 3-Month Change (%)"].clip(lower=0))
    priorities["Variability Score"] = _normalize_0_100(priorities["Price Variability CV (%)"])

    priorities["Monitoring Priority Score"] = (
        priorities["Overall Increase Score"] * 0.40
        + priorities["Recent Increase Score"] * 0.30
        + priorities["Variability Score"] * 0.30
    )

    priorities = priorities.sort_values(by="Monitoring Priority Score", ascending=False).reset_index(drop=True)
    priorities.insert(0, "Priority Rank", range(1, len(priorities) + 1))

    score_cols = [
        "Overall Increase Score",
        "Recent Increase Score",
        "Variability Score",
        "Monitoring Priority Score",
    ]
    priorities[score_cols] = priorities[score_cols].round(2)

    return indicators, priorities, period_note


# -------------------------------------------------------------------------
# PERSISTENCE, BACKUP, AND RESTORE
# -------------------------------------------------------------------------


def has_original_backup(base_dir: Path = Path(".")) -> bool:
    backup_path = base_dir / BACKUP_DIR
    return (
        (backup_path / PRICES_FILE.name).exists()
        and (backup_path / INDICATORS_FILE.name).exists()
        and (backup_path / PRIORITIES_FILE.name).exists()
    )


def ensure_original_backup(base_dir: Path = Path(".")) -> Path:
    """Create a one-time backup of the original project CSVs before the first permanent save."""
    backup_path = base_dir / BACKUP_DIR
    backup_path.mkdir(parents=True, exist_ok=True)
    for csv_file in (PRICES_FILE, INDICATORS_FILE, PRIORITIES_FILE):
        src = base_dir / csv_file.name
        dst = backup_path / csv_file.name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    return backup_path


def _check_files_writable(paths: Iterable[Path]) -> None:
    """Verify all target CSV files can be opened for writing before modifying any of them."""
    locked: List[str] = []
    for path in paths:
        if path.exists():
            try:
                with open(path, "r+"):
                    pass
            except PermissionError:
                locked.append(path.name)
    if locked:
        names = ", ".join(locked)
        raise PermissionError(
            f"Cannot overwrite locked file(s): {names}. "
            "Please close the file in Microsoft Excel, WPS Office, or any other program and try again."
        )


def save_merged_dataset_permanently(
    merged_prices: pd.DataFrame,
    indicators: pd.DataFrame,
    priorities: pd.DataFrame,
    base_dir: Path = Path("."),
) -> None:
    """Save merged prices, recalculated indicators, and priority results to project CSVs."""
    targets = [base_dir / PRICES_FILE.name]
    if not indicators.empty:
        targets.append(base_dir / INDICATORS_FILE.name)
    if not priorities.empty:
        targets.append(base_dir / PRIORITIES_FILE.name)

    _check_files_writable(targets)
    ensure_original_backup(base_dir)

    to_save = merged_prices.copy()
    to_save["Period"] = pd.to_datetime(to_save["Period"]).dt.strftime("%Y-%m-%d")
    to_save[STANDARD_PRICE_COLUMNS].to_csv(base_dir / PRICES_FILE.name, index=False)

    if not indicators.empty:
        indicators.to_csv(base_dir / INDICATORS_FILE.name, index=False)
    if not priorities.empty:
        priorities.to_csv(base_dir / PRIORITIES_FILE.name, index=False)


def restore_original_backup(base_dir: Path = Path(".")) -> bool:
    """Restore original backed-up CSV files if a backup exists."""
    if not has_original_backup(base_dir):
        return False
    targets = [base_dir / csv_file.name for csv_file in (PRICES_FILE, INDICATORS_FILE, PRIORITIES_FILE)]
    _check_files_writable(targets)
    backup_path = base_dir / BACKUP_DIR
    for csv_file in (PRICES_FILE, INDICATORS_FILE, PRIORITIES_FILE):
        shutil.copy2(backup_path / csv_file.name, base_dir / csv_file.name)
    return True


def build_sample_long_csv() -> str:
    """Return a clean sample CSV template users can download and try."""
    sample = pd.DataFrame(
        [
            {"Geolocation": "Philippines", "Commodity": "Rice (Well-Milled)", "Period": "2026-10-01", "Retail Price": 55.62},
            {"Geolocation": "Philippines", "Commodity": "Rice (Well-Milled)", "Period": "2026-11-01", "Retail Price": 56.10},
            {"Geolocation": "Philippines", "Commodity": "Rice (Well-Milled)", "Period": "2026-12-01", "Retail Price": 56.45},
            {"Geolocation": "Philippines", "Commodity": "Bangus (Milkfish)", "Period": "2026-10-01", "Retail Price": 171.89},
            {"Geolocation": "Philippines", "Commodity": "Bangus (Milkfish)", "Period": "2026-11-01", "Retail Price": 173.50},
        ]
    )
    return sample.to_csv(index=False)
