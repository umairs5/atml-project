"""Robust answer extraction and exact-match grading for GSM8K and MATH-500."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Tuple


@dataclass
class GradeResult:
    """Result of extracting and grading a model's response."""

    correct: int  # 1 if exact match, 0 otherwise
    pred_answer: Optional[str]
    gold_answer: str
    extraction_method: str


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

_FRAC_LATEX_RE = re.compile(
    r"^(?P<sign>-?)\s*\\(?:d|t)?frac\s*\{(?P<num>[^{}]+)\}\s*\{(?P<den>[^{}]+)\}$"
)
_SIMPLE_FRAC_RE = re.compile(r"^(?P<num>-?\d+(?:\.\d+)?)\s*/\s*(?P<den>-?\d+(?:\.\d+)?)$")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?)(?![A-Za-z0-9_])"
)
_ANSWER_PHRASE_RE = re.compile(
    r"(?:the\s+final\s+answer\s+is|final\s+answer\s*[:is]*|the\s+answer\s+is|"
    r"therefore\s*,?\s*(?:the\s+)?answer\s+is|answer\s*:)\s*[:$]?\s*([^\n;]+)",
    flags=re.IGNORECASE,
)


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last brace-balanced \\boxed{...} or \\fbox{...}."""
    if not text:
        return None
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return None

    for match in reversed(matches):
        start = match.end()
        depth = 1
        idx = start
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        if depth == 0:
            return text[start : idx - 1].strip()
    return None


def _clean_number_string(raw: str) -> str:
    """Clean currency symbols, commas, percent signs, and trailing punctuation."""
    s = raw.strip()
    # Strip surrounding LaTeX math delimiters
    s = s.strip("$").strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    # Remove \text{...} units or trailing words if preceded by a number
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    s = re.sub(r"\\(?:mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.strip().rstrip(".,;:")
    if s.startswith("+"):
        s = s[1:].strip()
    return s


def parse_numeric_value(raw: Optional[str]) -> Optional[float]:
    """Parse a numeric string, fraction, or simple LaTeX fraction into a float."""
    if raw is None:
        return None
    s = _clean_number_string(raw)
    if not s:
        return None

    # Handle \frac{a}{b}
    m = _FRAC_LATEX_RE.match(s)
    if m:
        num = parse_numeric_value(m.group("num"))
        den = parse_numeric_value(m.group("den"))
        if num is not None and den is not None and abs(den) > 1e-12:
            val = num / den
            return -val if m.group("sign") == "-" else val

    # Handle simple a/b
    m = _SIMPLE_FRAC_RE.match(s)
    if m:
        try:
            den = float(m.group("den"))
            if abs(den) > 1e-12:
                return float(m.group("num")) / den
        except ValueError:
            pass

    # Handle exact Fraction or float
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        pass

    try:
        val = float(s)
        if math.isfinite(val):
            return val
    except ValueError:
        pass

    return None


def _extract_first_number_from_clause(clause: str) -> Optional[str]:
    """Extract a clean numeric or LaTeX fraction token from an answer clause."""
    clause = clause.strip()
    boxed = extract_last_boxed(clause)
    if boxed is not None:
        return boxed
    # Check for LaTeX fraction inside clause
    frac_m = re.search(r"-?\s*\\(?:d|t)?frac\s*\{[^{}]+\}\s*\{[^{}]+\}", clause)
    if frac_m:
        return frac_m.group(0).strip()
    # Clean currency symbols before matching numbers
    cleaned = clause.replace("$", " ").replace(",", "")
    num_m = _NUMBER_TOKEN_RE.search(cleaned)
    if num_m:
        return num_m.group(1)
    return None


# ---------------------------------------------------------------------------
# GSM8K Extraction & Grading
# ---------------------------------------------------------------------------

def extract_gsm8k_gold(answer_field: str) -> str:
    """Extract the canonical ground-truth answer from GSM8K's `answer` field."""
    if "####" in answer_field:
        gold = answer_field.split("####")[-1].strip()
    else:
        gold = answer_field.strip()
    return _clean_number_string(gold)


def extract_gsm8k_prediction(text: str) -> Tuple[Optional[str], str]:
    """Extract predicted final numeric answer from a GSM8K model completion.

    Priority cascade:
      1. Last `#### <answer>` delimiter (canonical GSM8K format)
      2. Last brace-balanced `\\boxed{...}`
      3. Explicit answer phrases ("The final answer is ...", "Answer: ...")
      4. Last standalone numeric token in the completion
    """
    if not text or not text.strip():
        return None, "empty"

    # 1. Canonical #### delimiter (use last occurrence)
    if "####" in text:
        after_hash = text.split("####")[-1].strip().splitlines()[0].strip()
        cand = _extract_first_number_from_clause(after_hash)
        if cand is not None:
            return _clean_number_string(cand), "gsm8k_hash"

    # 2. Last \boxed{...}
    boxed = extract_last_boxed(text)
    if boxed is not None:
        cand = _extract_first_number_from_clause(boxed) or boxed
        return _clean_number_string(cand), "boxed"

    # 3. Explicit answer phrase (take last match)
    phrase_matches = list(_ANSWER_PHRASE_RE.finditer(text))
    for match in reversed(phrase_matches):
        cand = _extract_first_number_from_clause(match.group(1))
        if cand is not None:
            return _clean_number_string(cand), "answer_phrase"

    # 4. Fallback: last standalone numeric token
    cleaned_text = text.replace("$", " ")
    num_matches = list(_NUMBER_TOKEN_RE.finditer(cleaned_text))
    if num_matches:
        return _clean_number_string(num_matches[-1].group(1)), "last_number_fallback"

    return None, "none"


def grade_gsm8k(prediction_text: str, gold_answer_field: str, tol: float = 1e-6) -> GradeResult:
    """Grade a GSM8K response against the ground-truth answer field."""
    gold_clean = extract_gsm8k_gold(gold_answer_field)
    pred_clean, method = extract_gsm8k_prediction(prediction_text)

    if pred_clean is None:
        return GradeResult(
            correct=0,
            pred_answer=None,
            gold_answer=gold_clean,
            extraction_method=method,
        )

    # Exact string match first
    if pred_clean == gold_clean:
        return GradeResult(
            correct=1,
            pred_answer=pred_clean,
            gold_answer=gold_clean,
            extraction_method=method,
        )

    # Numeric equivalence (handles 72 == 72.0, 0.5 == 1/2, etc.)
    pred_num = parse_numeric_value(pred_clean)
    gold_num = parse_numeric_value(gold_clean)
    if pred_num is not None and gold_num is not None:
        is_match = math.isclose(pred_num, gold_num, rel_tol=tol, abs_tol=tol)
        return GradeResult(
            correct=1 if is_match else 0,
            pred_answer=pred_clean,
            gold_answer=gold_clean,
            extraction_method=method,
        )

    return GradeResult(
        correct=0,
        pred_answer=pred_clean,
        gold_answer=gold_clean,
        extraction_method=method,
    )


# ---------------------------------------------------------------------------
# MATH-500 Extraction & Grading
# ---------------------------------------------------------------------------

def normalize_math_expr(expr: str) -> str:
    """Normalize a MATH-500 LaTeX answer string for exact/symbolic comparison."""
    s = expr.strip()
    # Strip surrounding math delimiters
    s = s.strip("$").strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    if s.startswith(r"\[") and s.endswith(r"\]"):
        s = s[2:-2].strip()

    # Standardize LaTeX formatting tokens
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\!", "").replace(r"\,", "").replace(r"\;", "").replace(r"\:", "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    s = s.replace(r"\%", "").replace("%", "")

    # Unwrap \text{...} / \mathrm{...} / \textbf{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    # Remove thousands commas between digits only (preserve tuples like (1, 2))
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    # Handle shorthand \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"\\frac{\1}{\2}", s)
    # Collapse whitespace
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def extract_math500_prediction(text: str) -> Tuple[Optional[str], str]:
    """Extract predicted final answer for MATH-500."""
    if not text or not text.strip():
        return None, "empty"

    # 1. Last \boxed{...}
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed.strip(), "boxed"

    # 2. #### delimiter fallback
    if "####" in text:
        after_hash = text.split("####")[-1].strip().splitlines()[0].strip()
        if after_hash:
            return after_hash, "hash"

    # 3. Explicit answer phrase
    phrase_matches = list(_ANSWER_PHRASE_RE.finditer(text))
    if phrase_matches:
        return phrase_matches[-1].group(1).strip().rstrip("."), "answer_phrase"

    # 4. Last standalone number fallback
    num_matches = list(_NUMBER_TOKEN_RE.finditer(text.replace("$", " ")))
    if num_matches:
        return num_matches[-1].group(1).strip(), "last_number_fallback"

    return None, "none"


def _sympy_equivalent(expr_a: str, expr_b: str) -> bool:
    """Best-effort symbolic equivalence check via sympy (optional dependency)."""
    try:
        import sympy as sp
    except ImportError:
        return False

    def _to_sympy(s: str):
        # Convert simple \frac{a}{b} and \sqrt{a} to sympy-parseable syntax
        t = s
        while r"\frac{" in t:
            new_t = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
            if new_t == t:
                break
            t = new_t
        t = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", t)
        t = t.replace(r"\pi", "pi").replace("^", "**")
        return sp.sympify(t)

    try:
        sa = _to_sympy(expr_a)
        sb = _to_sympy(expr_b)
        diff = sp.simplify(sa - sb)
        return diff == 0
    except Exception:
        return False


def grade_math500(prediction_text: str, gold_answer: str, tol: float = 1e-6) -> GradeResult:
    """Grade a MATH-500 response against its ground-truth LaTeX answer."""
    gold_extracted = extract_last_boxed(gold_answer) or gold_answer
    gold_norm = normalize_math_expr(gold_extracted)
    pred_raw, method = extract_math500_prediction(prediction_text)

    if pred_raw is None:
        return GradeResult(
            correct=0,
            pred_answer=None,
            gold_answer=gold_norm,
            extraction_method=method,
        )

    pred_norm = normalize_math_expr(pred_raw)

    # 1. Normalized string match
    if pred_norm == gold_norm:
        return GradeResult(
            correct=1,
            pred_answer=pred_norm,
            gold_answer=gold_norm,
            extraction_method=method,
        )

    # 2. Numeric equivalence
    pred_num = parse_numeric_value(pred_norm)
    gold_num = parse_numeric_value(gold_norm)
    if pred_num is not None and gold_num is not None:
        if math.isclose(pred_num, gold_num, rel_tol=tol, abs_tol=tol):
            return GradeResult(
                correct=1,
                pred_answer=pred_norm,
                gold_answer=gold_norm,
                extraction_method=method,
            )

    # 3. Symbolic equivalence via sympy (best-effort)
    if _sympy_equivalent(pred_norm, gold_norm):
        return GradeResult(
            correct=1,
            pred_answer=pred_norm,
            gold_answer=gold_norm,
            extraction_method=method,
        )

    return GradeResult(
        correct=0,
        pred_answer=pred_norm,
        gold_answer=gold_norm,
        extraction_method=method,
    )


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------

def grade_answer(dataset: str, prediction_text: str, gold_answer: str) -> GradeResult:
    """Dispatch grading based on dataset name ('gsm8k' or 'math500')."""
    ds = dataset.lower().strip()
    if ds in {"gsm8k", "openai/gsm8k"}:
        return grade_gsm8k(prediction_text, gold_answer)
    if ds in {"math500", "math-500", "math", "hendrycks_math"}:
        return grade_math500(prediction_text, gold_answer)
    raise ValueError(f"Unsupported dataset for grading: {dataset!r}")
