"""NLP preprocessing, PII stripping, and technical token preservation for ResumeIQ."""

from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def _ensure_nltk_data() -> None:
    required = (
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    )
    for resource_path, package in required:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass


_ensure_nltk_data()

_KEEP_TECH_SHORT = {"c", "r", "go", "ai", "ml", "dl", "bi", "ui", "ux", "qa", "pr", "hr", "ca"}
try:
    _STOP_WORDS = set(stopwords.words("english")) - _KEEP_TECH_SHORT
except LookupError:
    _STOP_WORDS = set()
_LEMMATIZER = WordNetLemmatizer()

# Canonical token replacements protect punctuation-heavy tech/domain terms during normalization
_TECH_PROTECT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bc\+\+\b|\bc\+\+", re.IGNORECASE), " cpp "),
    (re.compile(r"\bc#", re.IGNORECASE), " csharp "),
    (re.compile(r"(?<!\w)\.net\b", re.IGNORECASE), " dotnet "),
    (re.compile(r"\bnode\.?js\b", re.IGNORECASE), " nodejs "),
    (re.compile(r"\bvue\.?js\b", re.IGNORECASE), " vuejs "),
    (re.compile(r"\bnext\.?js\b", re.IGNORECASE), " nextjs "),
    (re.compile(r"\bscikit[\s-]?learn\b", re.IGNORECASE), " scikitlearn "),
    (re.compile(r"\bci\s*/\s*cd\b", re.IGNORECASE), " cicd "),
    (re.compile(r"\bui\s*/\s*ux\b", re.IGNORECASE), " uiux "),
    (re.compile(r"\bhtml\s*/\s*css\b", re.IGNORECASE), " htmlcss "),
    (re.compile(r"\ba\s*/\s*b\s+testing\b", re.IGNORECASE), " abtesting "),
    (re.compile(r"\bpower\s+bi\b", re.IGNORECASE), " powerbi "),
    (re.compile(r"\bfp\s*&\s*a\b", re.IGNORECASE), " fpa "),
    (re.compile(r"\bm\s*&\s*a\b", re.IGNORECASE), " ma "),
    (re.compile(r"\bb2b\b", re.IGNORECASE), " b2b "),
    (re.compile(r"\brest\s*api(?:s)?\b", re.IGNORECASE), " restapi "),
    (re.compile(r"\bfast\s*api\b", re.IGNORECASE), " fastapi "),
    (re.compile(r"\bspring\s+boot\b", re.IGNORECASE), " springboot "),
    (re.compile(r"\biso\s*27001\b", re.IGNORECASE), " iso27001 "),
    (re.compile(r"\bowasp\s*top\s*10\b", re.IGNORECASE), " owasptop10 "),
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{3,5}")
_RESUME_HEADER_PII_RE = re.compile(
    r"Name:\s*[^|\n]+|Email:\s*[^|\n]+|Phone:\s*[^|\n]+|LinkedIn:\s*[^|\n]+|Location:\s*[^|\n]+|Open to:\s*[^|\n]+",
    re.IGNORECASE,
)
_JD_META_NOISE_RE = re.compile(
    r"Company:\s*[^|\n]+|Salary:\s*[^|\n]+|Team Size:\s*[^|\n]+|Interview Rounds:\s*[^|\n]+|PERKS:\s*[^|\n]+",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"[\u2022\u2023\u25E6\u2043\u2219\u25AA\u25CF\u25CB\uf0b7\uf0a7]")


def clean_raw_text(text: str) -> str:
    """Normalize line breaks, dataset delimiters, bullets, and whitespace."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    # Convert dataset '||' delimiters into clean line breaks when present
    if "||" in cleaned:
        cleaned = cleaned.replace("||", "\n")
    cleaned = _BULLET_RE.sub("• ", cleaned)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    out_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line or line == "---":
            blank_run += 1
            if blank_run <= 1 and out_lines:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(line)
    return "\n".join(out_lines).strip()


def strip_pii_and_noise(text: str) -> str:
    """Remove personal identifiers and non-predictive metadata (company, salary, perks) before modeling."""
    if not text:
        return ""
    cleaned = _RESUME_HEADER_PII_RE.sub(" ", text)
    cleaned = _JD_META_NOISE_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _PHONE_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_for_tfidf(
    text: str,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    strip_pii: bool = True,
) -> str:
    """Convert raw resume or JD text into normalized tokens safe for TF-IDF vectorization."""
    if not text or not isinstance(text, str):
        return ""

    working = clean_raw_text(text)
    if strip_pii:
        working = strip_pii_and_noise(working)

    for pattern, replacement in _TECH_PROTECT_PATTERNS:
        working = pattern.sub(replacement, working)

    working = working.lower()
    working = re.sub(r"[^a-z0-9\s]", " ", working)
    working = re.sub(r"\s+", " ", working).strip()
    if not working:
        return ""

    try:
        tokens = word_tokenize(working)
    except LookupError:
        tokens = working.split()

    result: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            continue
        if len(tok) == 1 and tok not in {"c", "r"}:
            continue
        if remove_stopwords and tok in _STOP_WORDS:
            continue
        if lemmatize:
            tok = _LEMMATIZER.lemmatize(tok)
        result.append(tok)

    return " ".join(result)
