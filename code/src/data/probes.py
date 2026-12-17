"""Official course examples and held-out phonetic diagnostic probes.

All source signatures of these probes are strictly excluded from training data
during cleaning so probe evaluation is always zero-leakage.
"""
from __future__ import annotations

from typing import List, Tuple

# Official examples from Cairo University NLP-Project-F26.pdf + mission phonetic checks
CORE_PHONETIC_PROBES: List[Tuple[str, str, str]] = [
    ("ana 3ayz aroo7 el gam3a", "أنا عايز أروح الجامعة", "franco"),
    ("enta 3amel eh?", "أنت عامل إيه؟", "franco"),
    ("ana mesh fahm el mawdoo3", "أنا مش فاهم الموضوع", "franco"),
    ("momken tesa3edny?", "ممكن تساعدني؟", "franco"),
    ("ana", "أنا", "franco"),
    ("3ayez", "عايز", "franco"),
    ("7abibi", "حبيبي", "franco"),
    ("5alas", "خلاص", "franco"),
    ("mesh 3aref", "مش عارف", "franco"),
    ("ba7ebak", "بحبك", "franco"),
    ("2alby", "قلبي", "franco"),
    ("computer", "كمبيوتر", "en"),
    ("meeting", "ميتينج", "en"),
    ("good morning", "جود مورنينج", "en"),
    ("ana 3andy meeting", "أنا عندي ميتينج", "mixed"),
    ("el project sa3b", "البروجيكت صعب", "mixed"),
    ("el meeting bokra", "الميتينج بكرة", "mixed"),
    ("hat el book", "هات البوك", "mixed"),
    ("eb3at el file bokra", "ابعت الفايل بكرة", "mixed"),
    ("share el post da", "شير البوست ده", "mixed"),
]

# Dedicated English loanword / phonetic pronunciation checks (never semantic translation)
ENGLISH_LOANWORD_PROBES: List[Tuple[str, str, str]] = [
    ("eat vegetables and sleep well.", "إيت فيجتابلز أند سليب ويل.", "en"),
    ("the effects of the industrial revolution were everywhere.", "ذي إفكتس أوف ذي إندستريال ريفولوشن وير إفري وير.", "en"),
    ("code computer", "كود كمبيوتر", "en"),
    ("share this post", "شير ذيس بوست", "en"),
    ("afro-latin project", "أفرو لاتين بروجيكت", "en"),
    ("share your opinion on", "شير يور أوبينيون أون", "en"),
    ("internet of things", "إنترنت أوف ثينجز", "en"),
    ("online video", "أونلاين فيديو", "en"),
    ("thank you", "ثانك يو", "en"),
    ("software engineering", "سوفتوير إنجينيرينج", "en"),
    ("machine learning", "ماشين ليرنينج", "en"),
]

ALL_PROBES: List[Tuple[str, str, str]] = CORE_PHONETIC_PROBES + ENGLISH_LOANWORD_PROBES
