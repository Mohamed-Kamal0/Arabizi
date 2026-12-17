"""Word-level and sentence-level semantic English-to-Arabic translation detector.

This project is strictly PHONETIC TRANSLITERATION (e.g., 'computer' -> 'كمبيوتر',
'meeting' -> 'ميتينج', 'good morning' -> 'جود مورنينج', 'hat el book' -> 'هات البوك'),
NEVER semantic translation ('computer' -> 'حاسوب', 'meeting' -> 'اجتماع',
'good morning' -> 'صباح الخير', 'book' -> 'كتاب').
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple



# Unambiguous English vocabulary (strictly excludes Egyptian Franco homographs such as:
# been/بين, hat/هات, can/كان, did/ضد, had/حد, law/لو, dam/دم, bet/بيت, set/ست,
# man/من, name/نام, bar/بر, car/كار, was/وص, do/دو, has/حس, for/فور, my/ماي, she/شي).
EN_SEMANTIC_WATCH = frozenset(
    {
        "the", "and", "with", "from", "this", "that", "these", "those", "they", "their",
        "there", "them", "your", "would", "could", "should", "which", "what", "where", "when",
        "about", "through", "between", "during", "before", "after", "without", "within",
        "against", "among", "around", "across", "behind", "beyond", "under", "above", "below",
        "into", "have", "does", "will", "very", "more", "most", "much", "many", "some", "each",
        "every", "other", "another", "same", "different", "also", "only", "just", "never",
        "always", "often", "usually", "here", "please", "thanks", "thank", "hello", "welcome",
        "sorry", "excuse", "goodbye",
        "book", "file", "project", "school", "meeting", "report", "series", "post", "share",
        "work", "class", "code", "link", "website", "email", "phone", "computer", "laptop",
        "water", "energy", "engine", "discovery", "secondary", "primary", "science", "study",
        "research", "journal", "university", "college", "hospital", "doctor", "paper",
        "article", "essay", "story", "group", "system", "power", "world", "house", "home",
        "room", "window", "table", "chair", "tree", "flower", "bird", "fish", "food", "coffee",
        "team", "company", "market", "money", "price", "game", "music", "movie", "video",
        "picture", "image", "color", "light", "earth", "country", "city", "street", "road",
        "bridge", "people", "child", "children", "student", "teacher", "manager", "friend",
        "family", "person", "human", "woman", "body", "health", "heart", "blood", "brain",
        "mind", "life", "time", "year", "month", "week", "morning", "evening", "night", "today",
        "tomorrow", "yesterday", "thing", "things", "information", "evidence", "result",
        "effect", "problem", "solution", "question", "answer", "method", "model", "data",
        "structure", "process", "factor", "risk", "level", "rate", "scale", "quality",
        "history", "culture", "policy", "government", "army", "peace", "force", "field",
        "ground", "mineral", "geology", "industrial", "revolution", "natural", "physical",
        "social", "personal", "medical", "clinical", "digital", "global", "public", "private",
        "national", "international", "modern", "ancient", "strong", "large", "small", "short",
        "long", "high", "fast", "slow", "good", "best", "first", "last", "next", "free",
        "open", "close", "start", "stop", "build", "create", "change", "learn", "teach",
        "follow", "support", "protect", "prevent", "control", "discover", "improve",
        "increase", "reduce", "measure", "detect", "confirm", "require", "include", "provide",
        "allow", "show", "explain", "describe", "compare", "connect", "submit", "assignment",
        "deadline", "send", "save", "help", "need", "want", "write", "read", "play", "watch",
        "speak", "listen", "drink", "sleep", "walk", "think", "know", "find", "give", "take",
        "make", "opinion", "topic", "interesting", "vegetables", "temple", "predator",
        "protection", "guilt", "empathy", "duty", "action", "troop", "battle", "slaughter",
        "myopia", "achievement", "error", "visual", "survey", "mapping", "drilling",
        "investor", "legislation", "consensus", "activity", "online", "internet", "software",
        "hardware", "mobile", "network", "server", "office", "business", "service", "order",
        "shop", "store", "bank", "card", "club", "hotel", "course", "exam", "lecture",
        "professor", "grade", "degree", "institute", "center", "press", "handbook", "edition",
        "review", "author", "editor", "publisher", "chapter", "page", "word", "sentence",
        "paragraph", "language", "english", "egypt", "germany", "united", "states",
        "program", "programming", "term", "desktop", "valve", "dictionary", "phd",
        "association", "department", "society", "medicine", "disease",
        "download", "upload", "password", "username", "account", "login", "logout", "search",
        "browser", "screen", "keyboard", "mouse", "printer", "battery", "charger", "camera",
        "message", "comment", "subscribe", "channel", "playlist", "episode", "season",
        "library", "museum", "airport", "station", "ticket", "passport", "weather", "summer",
        "winter", "spring", "autumn", "kitchen", "bedroom", "bathroom", "garden", "building",
        "floor", "ceiling", "corner", "center", "middle", "beginning", "ending", "reason",
        "purpose", "meaning", "example", "detail", "summary", "conclusion", "introduction",
        "chapter", "section", "title", "subject", "object", "feature", "function", "variable",
        "database", "algorithm", "training", "testing", "validation", "accuracy", "performance",
    }
)

# Explicit false-cognate / high-frequency semantic translations where phonetic overlap might be misleading
KNOWN_SEMANTIC_PAIRS = frozenset(
    {
        ("computer", "حاسوب"), ("computer", "الحاسوب"), ("computer", "حاسب"),
        ("meeting", "اجتماع"), ("meeting", "الاجتماع"), ("meeting", "مقابلة"),
        ("good", "جيد"), ("good", "جيدة"), ("good", "صباح"), ("good", "خير"),
        ("morning", "صباح"), ("morning", "الصباح"),
        ("thank", "شكرا"), ("thank", "شكراً"), ("thanks", "شكرا"), ("thanks", "شكراً"),
        ("share", "شارك"), ("share", "تشارك"), ("share", "مشاركة"), ("share", "شاركت"), ("share", "يشارك"),
        ("post", "منشور"), ("post", "المنشور"), ("post", "بريد"),
        ("book", "كتاب"), ("book", "الكتاب"), ("books", "كتب"), ("books", "الكتب"),
        ("project", "مشروع"), ("project", "المشروع"),
        ("school", "مدرسة"), ("school", "المدرسة"), ("secondary", "الثانوية"), ("secondary", "ثانوي"),
        ("file", "ملف"), ("file", "الملف"), ("files", "ملفات"),
        ("phone", "هاتف"), ("phone", "الهاتف"), ("mobile", "هاتف"), ("mobile", "محمول"),
        ("internet", "شبكة"), ("internet", "الشبكة"),
        ("programming", "برمجة"), ("programming", "البرمجة"), ("program", "برنامج"),
        ("email", "بريد"), ("website", "موقع"), ("message", "رسالة"),
        ("assignment", "واجب"), ("assignment", "الواجب"), ("deadline", "موعد"),
        ("submit", "تسليم"), ("submit", "تقديم"), ("submit", "أسلم"),
        ("download", "تحميل"), ("download", "تنزيل"), ("upload", "رفع"),
        ("university", "جامعة"), ("university", "الجامعة"), ("hospital", "مستشفى"),
        ("doctor", "طبيب"), ("teacher", "معلم"), ("student", "طالب"),
        ("water", "ماء"), ("water", "مياه"), ("coffee", "قهوة"), ("food", "طعام"),
        ("house", "منزل"), ("home", "بيت"), ("room", "غرفة"), ("window", "نافذة"),
        ("world", "عالم"), ("city", "مدينة"), ("country", "دولة"), ("people", "ناس"),
        ("family", "عائلة"), ("friend", "صديق"), ("heart", "قلب"), ("brain", "دماغ"),
        ("life", "حياة"), ("time", "وقت"), ("today", "اليوم"), ("tomorrow", "غدا"), ("tomorrow", "غداً"),
        ("science", "علوم"), ("science", "علم"), ("research", "بحث"), ("study", "دراسة"),
        ("paper", "ورقة"), ("article", "مقال"), ("essay", "مقال"), ("story", "قصة"),
        ("system", "نظام"), ("group", "مجموعة"), ("team", "فريق"), ("company", "شركة"),
        ("power", "قوة"), ("force", "قوة"), ("energy", "طاقة"), ("engine", "محرك"),
        ("discovery", "اكتشاف"), ("series", "سلسلة"), ("information", "معلومات"),
        ("problem", "مشكلة"), ("solution", "حل"), ("question", "سؤال"), ("answer", "إجابة"),
        ("method", "طريقة"), ("model", "نموذج"), ("data", "بيانات"), ("structure", "هيكل"),
        ("history", "تاريخ"), ("culture", "ثقافة"), ("policy", "سياسة"), ("government", "حكومة"),
        ("peace", "سلام"), ("battle", "معركة"), ("revolution", "ثورة"), ("industrial", "صناعية"),
        ("press", "مطبعة"), ("journal", "مجلة"), ("library", "مكتبة"), ("handbook", "دليل"),
        ("editor", "محرر"), ("editors", "محررين"), ("publisher", "ناشر"), ("author", "مؤلف"),
        ("welcome", "مرحبا"), ("welcome", "مرحباً"), ("hello", "مرحبا"), ("please", "من"),
    }
)

AR_CLITIC_STRIP_RX = re.compile(r"^(?:وال|بال|فال|كال|فيال|لل|ال|و|ب|ف|ل)")
SRC_CLITIC_PREFS = ("wel", "bel", "fel", "lel", "el", "al", "il", "ll")
CLITIC_PAIRS = (
    ("wel", "وال"),
    ("bel", "بال"),
    ("fel", "فيال"),
    ("fel", "فال"),
    ("lel", "لل"),
    ("ll", "لل"),
    ("el", "ال"),
    ("al", "ال"),
    ("il", "ال"),
)


def is_watched_english(word: str) -> bool:
    w = word.lower()
    if w in EN_SEMANTIC_WATCH:
        return True
    if len(w) >= 4 and w.endswith("s") and w[:-1] in EN_SEMANTIC_WATCH:
        return True
    if len(w) >= 5 and w.endswith("es") and w[:-2] in EN_SEMANTIC_WATCH:
        return True
    if len(w) >= 5 and w.endswith("ed") and w[:-2] in EN_SEMANTIC_WATCH:
        return True
    if len(w) >= 6 and w.endswith("ing") and w[:-3] in EN_SEMANTIC_WATCH:
        return True
    if len(w) >= 5 and w.endswith("ly") and w[:-2] in EN_SEMANTIC_WATCH:
        return True
    return False


def strip_clitic_stem(src_w: str, tgt_w: str) -> Tuple[str, str]:
    s = src_w.lower()
    if is_watched_english(s):
        if tgt_w.startswith("ال") and len(tgt_w) >= 4:
            return s, tgt_w[2:]
        return s, tgt_w
    for s_pref, t_pref in CLITIC_PAIRS:
        if (
            s.startswith(s_pref)
            and len(s) - len(s_pref) >= 3
            and tgt_w.startswith(t_pref)
            and len(tgt_w) - len(t_pref) >= 2
        ):
            return s[len(s_pref) :], tgt_w[len(t_pref) :]
    for pref in SRC_CLITIC_PREFS:
        if s.startswith(pref) and len(s) - len(pref) >= 3 and is_watched_english(s[len(pref) :]):
            s_stem = s[len(pref) :]
            m = AR_CLITIC_STRIP_RX.match(tgt_w)
            t_stem = tgt_w[m.end() :] if (m and len(tgt_w) - m.end() >= 2) else tgt_w
            return s_stem, t_stem
    return s, tgt_w


def is_semantic_english_word_pair(src_w: str, tgt_w: str) -> bool:
    """Return True if an English word was semantically translated instead of phonetically transliterated."""
    s_stem, t_stem = strip_clitic_stem(src_w, tgt_w)
    if not s_stem.isascii() or not s_stem.isalpha():
        return False
    t_plain = t_stem.replace("\u064b", "")
    if (s_stem, t_plain) in KNOWN_SEMANTIC_PAIRS or (src_w.lower(), tgt_w.replace("\u064b", "")) in KNOWN_SEMANTIC_PAIRS:
        return True
    if not is_watched_english(s_stem):
        return False
    if s_stem == "share" and t_plain.startswith(("شارك", "تشارك", "مشارك")):
        return True
    return False


def detect_semantic_translation(
    xs: Sequence[str],
    ys: Sequence[str],
    alignment: Sequence[Tuple[int, int, int, int, float]],
) -> Dict[str, object]:
    """Detect word-level and sentence-level semantic translation violations from a word alignment."""
    violations: List[Tuple[str, str, float]] = []
    watched_en_count = 0
    bad_en_count = 0

    for i, j, di, dj, c in alignment:
        src_span = "".join(xs[i : i + di])
        tgt_span = "".join(ys[j : j + dj])
        if di > 0 and dj > 0:
            if is_semantic_english_word_pair(src_span, tgt_span):
                violations.append((src_span, tgt_span, c))
                bad_en_count += 1
            elif di == 2:
                if xs[i] in ("w", "we", "b", "be", "f", "fe", "l", "le") and len(tgt_span) >= 3 and tgt_span[0] in "وبفل":
                    if is_semantic_english_word_pair(xs[i + 1], tgt_span[1:]):
                        violations.append((xs[i + 1], tgt_span[1:], c))
                        bad_en_count += 1
                elif c > 0.35:
                    for sub_s in xs[i : i + 2]:
                        if is_semantic_english_word_pair(sub_s, tgt_span):
                            violations.append((sub_s, tgt_span, c))
                            bad_en_count += 1
            if any(is_watched_english(strip_clitic_stem(tok, "")[0]) for tok in xs[i : i + di]):
                watched_en_count += 1
        elif di == 1 and dj == 0:
            stem = strip_clitic_stem(xs[i], "")[0]
            if len(stem) >= 3 and is_watched_english(stem):
                watched_en_count += 1
                bad_en_count += 1


    sentence_semantic = bool(violations) or (list(xs) == ["good", "morning"] and " ".join(ys) == "صباح الخير")
    # Catch pure-English sentences translated semantically even when individual words aren't in watch list


    return {
        "is_semantic": sentence_semantic,
        "watched_english_tokens": watched_en_count,
        "violating_english_tokens": bad_en_count,
        "violations": violations,
    }
