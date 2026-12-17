"""Lossless, evidence-preserving text normalization, structural validation, and script auditing.

Key design principles derived from full-corpus forensic audit of dataset.csv:
1. Preserve meaningful Arabic orthographic distinctions: never merge ه/ة, ي/ى, or hamza forms.
2. Preserve authentic target digit script (raw targets are 91.7% Western 0-9, 8.3% Arabic-Indic ٠-٩)
   and standard punctuation (. , ، : ; ؛ ? ؟ ! - ( ) " % /). Never blindly overwrite digits or strip
   punctuation from targets.
3. Preserve meaningful Arabizi phoneme digits (2, 3, 5, 6, 7, 8, 9) and digraph apostrophes (3', 7', 6', 9').
4. Detect and flag mixed Arabic contamination inside Franco sources, garbled LLM Franco, URLs,
   HTML/wiki/pipe markup, academic bibliographies, SEO spam, and cross-script numeric mismatches.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from ..utils.io import blake2b_64

# ---------------------------------------------------------------------------
# Unicode character classes & normalization maps
# ---------------------------------------------------------------------------
ZERO_WIDTH_RX = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad\u061c]")
WHITESPACE_RX = re.compile(r"[ \t\f\v\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
MULTI_NEWLINE_RX = re.compile(r"\r\n|\r")

AR_LETTERS = "\u0621-\u063a\u0641-\u064a\u066e\u066f\u0671-\u06d3\u06fa-\u06fc"
AR_MARKS = "\u064b-\u065f\u0670"
AR_LETTER_RX = re.compile(f"[{AR_LETTERS}]")
AR_WORD_RX = re.compile(rf"[{AR_LETTERS}\u064b]+")
ALL_HARAKAAT_RX = re.compile(f"[{AR_MARKS}]")
SPORADIC_HARAKAAT_RX = re.compile(r"[\u064c-\u065f\u0670]")  # preserves tanween fath (U+064B)

# Normalize Persian/Urdu/presentation variants to canonical Arabic forms without merging ه/ة, ي/ى, or hamzas.
AR_VARIANT_MAP = str.maketrans(
    {
        "ک": "ك",
        "ی": "ي",
        "ہ": "ه",
        "ھ": "ه",
        "ے": "ي",
        "ۀ": "ة",
        "ٱ": "ا",
        "ڈ": "د",
        "ڑ": "ر",
    }
)

SMART_PUNCT_MAP = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "`": "'",
        "´": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "–": "-",
        "—": "-",
        "−": "-",
        "…": "...",
    }
)

AR_TO_ASCII_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ASCII_TO_AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

LONG_CHAR_REPEAT_RX = re.compile(r"([a-zA-Z])\1{3,}")
LONG_VOWEL_REPEAT_RX = re.compile(r"([aeiouAEIOU])\1{2,}")
SPACE_BEFORE_AR_PUNCT_RX = re.compile(r"\s+([،؛؟!])")
DUP_AR_PUNCT_RX = re.compile(r"([،؛؟])\1+")

# ---------------------------------------------------------------------------
# Structural / noise detectors
# ---------------------------------------------------------------------------
URL_RX = re.compile(r"(?i)(?:https?://|www\.|\b[a-z0-9.-]+\.(?:com|org|net|edu|gov|io|eg)\b)\S*")
EMAIL_RX = re.compile(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b")
HTML_TAG_RX = re.compile(r"</?[a-zA-Z][^>]{0,80}>")
MARKUP_JUNK_RX = re.compile(r"[|<>\\{}\[\]~^_]|//|[^\w\s]{5,}")
CODE_OR_DICT_RX = re.compile(
    r"^\s*(?:noun|verb|adj|adv|pron|prep|conj)\.\s+|"
    r"\b(?:def|class|function|const|let|var)\s+[a-z_]\w*\s*[\(=]|"
    r":\s*pass\b|=>|==|!=|<=|>=|\s=\s",
    re.I,
)
# Garbled LLM Arabizi like t5'6ee3, 7'6a'6'6, 2an'6'6, b3'5'5
GARBLED_FRANCO_RX = re.compile(
    r"(?!3'6)[2356789]'[2356789]|(?:[2356789]'|'[2356789]){2,}|5'|"
    r"[a-z0-9]+'[a-z0-9]+'[a-z0-9]+|"
    r"\b[a-z]*[2356789]{3,}[a-z]+\b|"
    r"\b[a-z]{1,2}[2356789]'[2356789]'[a-z0-9']*\b",
    re.I,
)
FILE_EXT_RX = re.compile(
    r"\b[a-z0-9_-]+\.(?:pdf|docx?|xlsx?|pptx?|bcks|html?|php|exe|zip|rar|jpe?g|png|gif|mp[34]|csv|json|xml|py|js|cpp)\b",
    re.I,
)
PHONE_OR_IP_RX = re.compile(r"\+\d{1,3}[\s-]\d{2,}|\b\d{1,3}(?:\.\d{1,3}){3}\b")
LONG_TOKEN_RX = re.compile(r"[a-zA-Z0-9]{35,}")

CITATION_PATTERNS = (
    re.compile(r"\b[a-z]{2,},\s*[a-z]\.\s*(?:[a-z]\.\s*)?(?:,|&|\band\b|\(\d{4}\))", re.I),
    re.compile(r"^[a-z-]{2,},\s*[a-z]\.?$", re.I),
    re.compile(r"\b\d{1,4}\s*\(\d{1,3}[^)]{0,10}\)\s*[:,]\s*\d{1,5}\s*-\s*\d{1,5}\b", re.I),
    re.compile(
        r"\b(?:et\s+al\.?|doi:|isbn|issn|pp\.\s*\d+|p\.\s*\d+\s*-\s*\d+|vol\.\s*\d+|"
        r"university\s+press|ph\.?d\.?,\s)",
        re.I,
    ),
    re.compile(r"\(eds?\.\)|,\s*m\.?d\.?,", re.I),
    re.compile(r"\(\s*(?:18|19|20)\d{2}\s*\)\."),
)

# Standalone number extraction (cross-script, excluding Arabizi consonant digits inside words)
SRC_THOUSANDS_RX = re.compile(r"(?<=\d),(?=\d{3}\b)")
TGT_THOUSANDS_RX = re.compile(r"(?<=[0-9٠-٩])[,،٬](?=[0-9٠-٩]{3}\b)")
NUM_UNIT_SUF = r"(?:st|nd|rd|th|s|am|pm|km|cm|mm|kg|mg|ml|gb|mb|kb|hz|mhz|ghz|%)?"
SRC_NUM_RX = re.compile(
    rf"(?<![a-zA-Z0-9'])(?:(wel|bel|fel|lel|el|al|il|ll|we|wa|fe|be|le|w|b|f|l)-?)([0-9]{{2,}})(?={NUM_UNIT_SUF}(?![a-zA-Z0-9']))|"
    rf"(?<![a-zA-Z0-9'])([0-9]{{2,}})(?={NUM_UNIT_SUF}(?![a-zA-Z0-9']))|"
    r"(?<![a-zA-Z0-9'])([0-9])(?![a-zA-Z0-9'])",
    re.I,
)
TGT_NUM_RX = re.compile(r"[0-9٠-٩۰-۹]+")

# Abbreviation-safe sentence splitter
SENTENCE_SPLIT_RX = re.compile(r"(?<=[.!?؟؛;])\s+")
ABBREV_END_RX = re.compile(
    r"(?:^|\s)(?:[a-z]|[0-9]{1,3}|dr|mr|mrs|ms|prof|st|jr|sr|vs|etc|vol|no|p|pp|ed|eds|"
    r"al|inc|ltd|co|fig|eq|ref|ch|sec|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"a\.d|b\.c|u\.s|u\.k|ph\.d|م|د|أ|ب|ج|س|ص|ه|و|ت|إلخ)\.$",
    re.I,
)

# Language-evidence tagging (strictly excludes Egyptian Franco homographs!)
EN_EVIDENCE_WORDS = (
    r"the|is|are|were|with|you|your|this|that|of|and|from|have|they|their|"
    r"would|could|should|which|what|where|when|there|into|about|will|our|please|thanks|"
    r"why|who|does|not|submit|assignment|deadline|meeting|email|file|report|class|project|"
    r"work|today|tomorrow|school|manager|share|post|force|energy|hello|good|morning|thank|"
    r"need|want|send|help|save|download|online|computer|phone|book|books|video|link|website|"
    r"code|system|software|mobile|laptop|internet|social|media|data|group|team|game|series|"
    r"story|paper|study|research|science|journal|university|college|hospital|water|"
    r"power|world|time|city|house|room|page|word|check|click|open|start|stop|play|watch|"
    r"read|write|chat|message|account|login|update|upload|office|company|market|price|order|"
    r"shop|store|bank|card|club|hotel|coffee|food|course|exam|lecture|student|teacher|professor|"
    r"program|programming|dictionary|desktop|association|department|society|medicine|disease"
)
FR_EVIDENCE_WORDS = (
    r"el|elly|elli|illi|ely|ally|ana|enta|enti|ento|ehna|e7na|howa|hwa|heya|hya|homa|homma|"
    r"eh|eih|eeh|dah|da|di|deh|dee|fe|fi|fee|fel|mesh|mish|msh|men|min|mn|3ayz|3ayez|3aiz|3ayza|"
    r"arooh|aroo7|beet|kant|kan|kanet|kano|kaman|kamen|kman|awl|awel|keda|kida|kda|"
    r"3ala|3la|3al|3ashan|3shan|3lshan|3an|3n|bas|bs|bardo|bardoo|brdo|wala|wla|ya3ni|ya3ny|y3ny|"
    r"aw|lazem|lazzem|lzm|momken|mmkn|haga|7aga|7agat|gedan|geddan|gdn|awy|awe|awi|delwa2ty|dlwa2ty|ba2a|"
    r"b2a|zay|zy|zey|tany|tanya|kteer|ketir|ktir|shwaya|shwya|kol|kl|kolo|kollo|bel|lel|ll|wel|"
    r"mafeesh|mafesh|mafish|mfish|yeb2a|yb2a|ezay|ezzay|leeh|leh|feen|emta|meen|kwayes|kways|kwys|7elw|helw|"
    r"masr|masry|masrya|masreya|bokra|elnaharda|naharda|embare7|shoof|shof|shwf|yalla|yala|tab3an|akeed|akid|aslan|"
    r"laken|lkn|lw|lama|lamma|lma|ba3d|b3d|abl|2abl|gowa|barra|ta7t|fo2|2odam|wara|ma3|m3|ma3a|"
    r"3and|3ando|3andak|3andena|3andy|beta3|bta3|bt3|beta3t|beta3et|beta3o|beta3ha|beta3hom|ya|w|yarab|rabena|allah|"
    r"inshallah|enshallah|geeb|eb3at|aywa|la2|5od|khod|2ol|2ool|by2ol|bey2ol|2al|qal|3amel|3amla|"
    r"mohem|mohim|mawgood|mawdoo3|mawdo3|enno|eno|enaha|enha|sa7|ghalat|3'alat|khales|5ales|7abibi|5alas|ba7ebak"
)
EN_RX = re.compile(rf"(?i)\b(?:{EN_EVIDENCE_WORDS})\b")
FR_RX = re.compile(rf"(?i)(?:\b(?:{FR_EVIDENCE_WORDS})\b|\b(?:el|al|il)-[a-z0-9]|[a-z][2356789]|[2356789][a-z]|[23679]')")

NONWORD_RX = re.compile(r"[\W_]+", re.UNICODE)


def basic_unicode_clean(text: str) -> str:
    """Apply NFKC, strip zero-width/bidi invisibles, normalize line endings and spaces."""
    if not isinstance(text, str):
        return ""
    text = MULTI_NEWLINE_RX.sub("\n", text)
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH_RX.sub("", text)
    text = WHITESPACE_RX.sub(" ", text)
    return text.strip()


def normalize_source(
    text: str,
    *,
    lowercase: bool = False,
    cap_repeats: bool = True,
) -> Tuple[str, List[str]]:
    """Normalize Franco source text while preserving Arabizi digits, punctuation, and audit trail."""
    changes: List[str] = []
    if not isinstance(text, str):
        return "", ["non_string"]
    orig = text
    out = basic_unicode_clean(text)
    if out != orig:
        changes.append("unicode_or_whitespace")

    quoted = out.translate(SMART_PUNCT_MAP)
    if quoted != out:
        changes.append("smart_quotes_dashes")
        out = quoted

    if cap_repeats:
        capped = LONG_VOWEL_REPEAT_RX.sub(r"\1\1", out)
        capped = LONG_CHAR_REPEAT_RX.sub(r"\1\1", capped)
        if capped != out:
            changes.append("cap_char_repeats")
            out = capped

    if lowercase:
        lowered = out.lower()
        if lowered != out:
            changes.append("lowercase")
            out = lowered

    out = " ".join(out.split())
    return out, changes


def normalize_target(
    text: str,
    *,
    strip_sporadic_harakaat: bool = True,
    strip_all_diacritics: bool = False,
    remove_tatweel: bool = True,
    normalize_persian_variants: bool = True,
) -> Tuple[str, List[str]]:
    """Normalize Arabic target while preserving ه/ة, ي/ى, hamzas, authentic digits (0-9/٠-٩), and punctuation."""
    changes: List[str] = []
    if not isinstance(text, str):
        return "", ["non_string"]
    orig = text
    out = basic_unicode_clean(text)
    if out != orig:
        changes.append("unicode_or_whitespace")

    if normalize_persian_variants:
        mapped = out.translate(AR_VARIANT_MAP)
        if mapped != out:
            changes.append("arabic_variant_norm")
            out = mapped

    if remove_tatweel and "ـ" in out:
        out = out.replace("ـ", "")
        changes.append("remove_tatweel")

    # Canonicalize tanween-alef order: ً + ا -> ا + ً
    tanween_fixed = out.replace("\u064b\u0627", "\u0627\u064b").replace("\u064b\u0649", "\u0649\u064b")
    if tanween_fixed != out:
        changes.append("tanween_order")
        out = tanween_fixed

    if strip_all_diacritics:
        stripped = ALL_HARAKAAT_RX.sub("", out)
        if stripped != out:
            changes.append("strip_all_diacritics")
            out = stripped
    elif strip_sporadic_harakaat:
        stripped = SPORADIC_HARAKAAT_RX.sub("", out)
        if stripped != out:
            changes.append("strip_sporadic_harakaat")
            out = stripped

    spaced = DUP_AR_PUNCT_RX.sub(r"\1", SPACE_BEFORE_AR_PUNCT_RX.sub(r"\1", out))
    spaced = " ".join(spaced.split())
    if spaced != out:
        changes.append("arabic_punct_spacing")
        out = spaced

    return out, changes


def source_mode(text: str) -> str:
    """Classify source linguistic evidence: franco, mixed, en, or unknown."""
    en_n = len(EN_RX.findall(text))
    fr_n = len(FR_RX.findall(text))
    if en_n and fr_n:
        return "mixed"
    if en_n and not fr_n:
        return "en"
    if fr_n:
        return "franco"
    return "unknown"


def is_valid_source_script(text: str) -> bool:
    """Verify source contains Latin/Arabizi script (no stray Arabic/CJK/Cyrillic/control garbage)."""
    if not text or not text.strip():
        return False
    if "\ufffd" in text:
        return False
    if AR_LETTER_RX.search(text):
        return False
    has_alnum = False
    for ch in text:
        if ch.isascii():
            if ch.isalnum():
                has_alnum = True
            elif not (ch.isprintable() or ch.isspace()):
                return False
        elif ch.isspace() or ch in "‘’“”–—…°€£":
            continue
        elif ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN "):
            has_alnum = True
        else:
            return False
    return has_alnum and any(c.isalpha() for c in text)


def is_valid_target_script(text: str, max_latin_ratio: float = 0.0) -> bool:
    """Verify target is valid Arabic script (optionally allowing small acronym ratio if configured)."""
    if not text or not text.strip() or "\ufffd" in text:
        return False
    if not AR_LETTER_RX.search(text):
        return False
    alpha_total = 0
    non_arabic_alpha = 0
    for ch in text:
        if ch.isalpha():
            alpha_total += 1
            if not AR_LETTER_RX.fullmatch(ch):
                non_arabic_alpha += 1
    if alpha_total == 0:
        return False
    if max_latin_ratio <= 0.0:
        return non_arabic_alpha == 0
    return (non_arabic_alpha / alpha_total) <= max_latin_ratio


def is_academic_citation(text: str) -> bool:
    return any(rx.search(text) for rx in CITATION_PATTERNS)


def is_markup_or_spam(text: str) -> bool:
    if (
        URL_RX.search(text)
        or EMAIL_RX.search(text)
        or HTML_TAG_RX.search(text)
        or MARKUP_JUNK_RX.search(text)
        or CODE_OR_DICT_RX.search(text)
        or GARBLED_FRANCO_RX.search(text)
        or FILE_EXT_RX.search(text)
        or PHONE_OR_IP_RX.search(text)
        or LONG_TOKEN_RX.search(text)
    ):
        return True
    if len(text) >= 10:
        symbols = sum(not c.isalnum() and not c.isspace() for c in text)
        if symbols / len(text) > 0.25:
            return True
    words = text.lower().split()
    if len(words) >= 12:
        if len(set(words)) / len(words) < 0.45:
            return True
        trigrams = Counter(zip(words, words[1:], words[2:]))
        if trigrams and trigrams.most_common(1)[0][1] >= 3:
            return True
    return False


def extract_source_numbers(text: str) -> List[str]:
    cleaned = SRC_THOUSANDS_RX.sub("", text.translate(AR_TO_ASCII_DIGITS))
    return [m.group(2) or m.group(3) or m.group(4) for m in SRC_NUM_RX.finditer(cleaned)]


def extract_target_numbers(text: str) -> List[str]:
    cleaned = TGT_THOUSANDS_RX.sub("", text)
    return [m.group().translate(AR_TO_ASCII_DIGITS) for m in TGT_NUM_RX.finditer(cleaned)]


def numbers_match(source: str, target: str) -> bool:
    """Compare standalone numeric values across Western (0-9) and Arabic-Indic (٠-٩) scripts."""
    return extract_source_numbers(source) == extract_target_numbers(target)


def length_ratio_ok(source: str, target: str) -> bool:
    n_src = sum(c.isalnum() for c in source)
    n_tgt = sum(c.isalnum() for c in target)
    if n_src < 2 or n_tgt < 2:
        return False
    ratio = n_tgt / n_src
    if n_src <= 5:
        return 0.35 <= ratio <= 1.75
    return 0.40 <= ratio <= 1.45


def split_sentences(text: str) -> List[str]:
    """Abbreviation-safe sentence splitter."""
    raw = [part.strip() for part in SENTENCE_SPLIT_RX.split(text.strip()) if part.strip()]
    if len(raw) <= 1:
        return raw
    merged = [raw[0]]
    for part in raw[1:]:
        if ABBREV_END_RX.search(merged[-1]):
            merged[-1] = merged[-1] + " " + part
        else:
            merged.append(part)
    return merged


def structural_rejection_reason(
    source: str,
    target: str,
    max_len: int = 300,
) -> Optional[str]:
    """Fast structural/script/numeric pre-filter returning rejection reason or None."""
    if not source or not target:
        return "empty"
    if max(len(source), len(target)) > max_len:
        return "over_max_length"
    if "\ufffd" in source or "\ufffd" in target:
        return "unicode_replacement_char"
    if AR_LETTER_RX.search(source):
        return "arabic_contamination_in_source"
    if not is_valid_source_script(source):
        return "invalid_source_script"
    if is_markup_or_spam(source):
        return "markup_garbled_or_spam"
    if is_academic_citation(source):
        return "academic_citation"
    if URL_RX.search(target) or EMAIL_RX.search(target) or HTML_TAG_RX.search(target):
        return "target_markup_or_url"
    if not is_valid_target_script(target, max_latin_ratio=0.0):
        return "invalid_target_script"
    if not numbers_match(source, target):
        return "numeric_mismatch"
    if not length_ratio_ok(source, target):
        return "length_ratio_outlier"
    return None


# ---------------------------------------------------------------------------
# Deterministic grouping & leakage-prevention signatures
# ---------------------------------------------------------------------------
def source_doc_key(source: str) -> bytes:
    """Normalized document hash independent of punctuation, casing, and whitespace."""
    canon = NONWORD_RX.sub("", basic_unicode_clean(source).casefold())
    return blake2b_64(canon or source.casefold().strip())


def consonant_family(text: str) -> str:
    """Coarse consonant signature grouping vowel and repetition spelling variants."""
    cleaned = re.sub(r"[^a-z0-9]", "", basic_unicode_clean(text).lower())
    dedup = re.sub(r"(.)\1+", r"\1", cleaned)
    skel = re.sub(r"[aeiou]", "", dedup)
    return skel or basic_unicode_clean(text).casefold()


def leakage_signatures(source: str) -> Iterable[bytes]:
    """Yield exact, consonant-family, and 1-word-deletion signatures for leakage protection."""
    clean_s = basic_unicode_clean(source).lower()
    yield blake2b_64("exact|" + NONWORD_RX.sub("", clean_s))
    yield blake2b_64("fam|" + consonant_family(clean_s))
    words = clean_s.split()
    if 5 <= len(words) <= 64:
        fams = [consonant_family(w) for w in words]
        yield blake2b_64("w|" + " ".join(fams))
        for i in range(len(fams)):
            yield blake2b_64("w|" + " ".join(fams[:i] + fams[i + 1 :]))
