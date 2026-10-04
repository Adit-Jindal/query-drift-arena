"""
submission/lm_utils.py

Small, shared, non-graded utilities for building unigram language-model
statistics. You are welcome to use this as-is -- tokenising text and
counting terms is plumbing, not the ranking/feedback logic the assignment
grades -- or replace it with your own (e.g. if you want stemming or a
different tokenisation scheme; nothing here is required).

Design note (why per-document term counts are computed lazily): you are
never asked to rank the whole corpus (see docs/SUBMISSION_INTERFACE.md --
score_candidates()/relevance_model_feedback() only ever score the
provided candidate pool, at most ~100 documents). Eagerly tokenising and
counting terms for every document in a several-hundred-thousand-document
corpus up front, when at most ~100 of them will ever actually be scored
for a given query, would reintroduce exactly the kind of indexing-at-scale
engineering Assignment 1 already covered and this assignment is
deliberately not re-testing. CollectionStats below still reads the whole
corpus once in prepare() -- collection-wide background statistics
(P(w|C), Section 3.1) legitimately need that -- but per-document term
counts are computed only for documents you actually ask about, the first
time you ask, and cached from then on.
"""
import re
from collections import Counter
from typing import Dict, List, Optional

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "s", "t", "can", "will", "just", "don",
    "should", "now", "d", "ll", "m", "o", "re", "ve", "y", "ain",
    "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven", "isn",
    "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn",
    "weren", "won", "wouldn",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_COMPOUND_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_TOKENIZER: Optional[Tokenizer] = None
MIN_RAW_LENGTH = 5
MIN_STOPWORD_FRAC = 0.3


def _raw_tokens(query: str) -> List[str]:
    """Light split, no stopword removal, no stemming -- just enough
    structure to measure query REGISTER before deciding how to score it."""
    return _TOKEN_RE.findall(query.lower())

def _is_verbose_nl_query(query: str) -> bool:
    raw = _raw_tokens(query)
    if not raw:
        return False
    stopword_frac = sum(1 for t in raw if t in _STOPWORDS) / len(raw)
    # both conditions matter: a long keyword list isn't "verbose" just
    # because it's long; a short fragment isn't "verbose" just because
    # it has one stopword in it.
    return len(raw) >= MIN_RAW_LENGTH and stopword_frac >= MIN_STOPWORD_FRAC

def choose_smoothing(query: str) -> str:
    return "jm" if _is_verbose_nl_query(query) else "dirichlet"


_STEM_CACHE = {}

def _measure(stem):
    """Count vowel-run -> consonant-run transitions in `stem`."""
    form = []
    for i, ch in enumerate(stem):
        if ch in "aeiou":
            form.append("v")
        elif ch == "y" and i > 0 and form and form[-1] == "c":
            form.append("v")
        else:
            form.append("c")
    return "".join(form).count("vc")

def _contains_vowel(stem):
    for i, ch in enumerate(stem):
        if ch in "aeiou":
            return True
        if ch == "y" and i > 0:
            return True
    return False

def _ends_double_consonant(stem):
    return len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiou"

def _ends_cvc(stem):
    if len(stem) < 3:
        return False
    a, b, c = stem[-3], stem[-2], stem[-1]
    return a not in "aeiou" and b in "aeiou" and c not in "aeiouwxy"

def _strip_if(word, suffix, replacement, min_measure=None, require_vowel=False):
    if not word.endswith(suffix):
        return None
    stem = word[: len(word) - len(suffix)]
    if require_vowel and not _contains_vowel(stem):
        return None
    if min_measure is not None and _measure(stem) < min_measure:
        return None
    return stem + replacement

def _porter_stem(word):
    if len(word) <= 2:
        return word
    w = word

    for suf, repl in [("sses", "ss"), ("ies", "i"), ("ss", "ss"), ("s", "")]:
        if w.endswith(suf):
            w = w[: len(w) - len(suf)] + repl
            break

    applied_ed_ing = False
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-3] + "ee"
    else:
        for suf in ("ed", "ing"):
            if w.endswith(suf):
                stem = w[: len(w) - len(suf)]
                if _contains_vowel(stem):
                    w, applied_ed_ing = stem, True
                break
    if applied_ed_ing:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _ends_double_consonant(w) and w[-1] not in "lsz":
            w = w[:-1]
        elif _measure(w) == 1 and _ends_cvc(w):
            w += "e"

    if w.endswith("y") and _contains_vowel(w[:-1]):
        w = w[:-1] + "i"

    for suf, repl in [
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
        ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
        ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
        ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
        ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
    ]:
        r = _strip_if(w, suf, repl, min_measure=1)
        if r is not None:
            w = r
            break

    for suf, repl in [
        ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
        ("ical", "ic"), ("ful", ""), ("ness", ""),
    ]:
        r = _strip_if(w, suf, repl, min_measure=1)
        if r is not None:
            w = r
            break

    handled = False
    for suf in [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
        "ment", "ent", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
    ]:
        if w.endswith(suf):
            stem = w[: len(w) - len(suf)]
            if _measure(stem) > 1:
                w = stem
            handled = True
            break
    if not handled and w.endswith("ion"):
        stem = w[:-3]
        if _measure(stem) > 1 and stem and stem[-1] in "st":
            w = stem

    if w.endswith("e"):
        stem = w[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            w = stem

    if _measure(w) > 1 and _ends_double_consonant(w) and w.endswith("l"):
        w = w[:-1]

    return w

def _stem(token):
    """Cached stem lookup -- plain dict, shared by every Tokenizer
    instance since _STEM_CACHE is a module global, not per-instance."""
    cached = _STEM_CACHE.get(token)
    if cached is None:
        cached = _porter_stem(token)
        _STEM_CACHE[token] = cached
    return cached

# --- Tokenizer --------------------------------------------------------
class Tokenizer:
    def __init__(self, use_stopwords: bool = True, use_stemmer: bool = True,
                 stopword_set: str = "standard", preserve_compounds: bool = False,
                 use_bigrams: bool = False):
        self.use_stopwords = use_stopwords
        self.use_stemmer = use_stemmer
        self.stopword_set = stopword_set
        self.preserve_compounds = preserve_compounds
        self.use_bigrams = use_bigrams
        self.config = {
            "stopwords": use_stopwords,
            "stemming": use_stemmer,
            "stopword_set": stopword_set,
            "preserve_compounds": preserve_compounds,
            "use_bigrams": use_bigrams,
        }
        self._stopword_words = _STOPWORDS
        self._stem = _stem if self.use_stemmer else (lambda t: t)

    def tokenize(self, text):
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        if self.use_stopwords:
            tokens = [t for t in tokens if t not in self._stopword_words]
        tokens = [self._stem(t) for t in tokens]

        extra = []
        if self.preserve_compounds:
            for m in _COMPOUND_RE.finditer(lowered):
                extra.append(m.group(0).replace("-", "_"))
        if self.use_bigrams:
            for i in range(len(tokens) - 1):
                extra.append(tokens[i] + "_" + tokens[i + 1])

        return tokens + extra

    
# def tokenize(text: str) -> List[str]:
#     """Lowercase, alphanumeric-token tokeniser. Deliberately simple (no
#     stemming, no stopword removal) -- add either yourself if you want them;
#     just apply the same tokenize() consistently to documents and queries."""
#     return _TOKEN_RE.findall(text.lower())


class CollectionStats:
    """Collection-wide unigram statistics, plus on-demand per-document
    term counts for whichever documents you actually look up (typically:
    whatever candidate_doc_ids the harness gave you for the current
    query -- see submission/feedback.py).

    Built once in prepare() via from_corpus(). collection_term_counts /
    collection_length are computed eagerly (one pass over the whole
    corpus -- this is the legitimate, unavoidable cost of estimating a
    background language model). Per-document term counts are computed
    lazily via doc_term_counts(doc_id) and cached, so a corpus with
    500,000 documents costs no more per-query than however many candidate
    documents you're actually asked to score.
    """

    def __init__(self) -> None:
        self.doc_texts: Dict[str, str] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.collection_term_counts: Counter = Counter()
        self.collection_length: int = 0
        self.doc_ids: List[str] = []
        self._term_counts_cache: Dict[str, Counter] = {}
        self.tokenizer: Optional[Tokenizer] = Tokenizer()

    def add_document(self, doc_id: str, text: str) -> None:
        """Called once per document during from_corpus() -- tokenises
        every document exactly once, to build the collection-wide
        background model. Per-document Counters are NOT retained here
        (see doc_term_counts() below); only aggregate collection counts
        and the raw text (needed later if this doc_id turns out to be a
        candidate) are kept."""
        tokens = self.tokenizer.tokenize(text)
        counts = Counter(tokens)
        self.doc_texts[doc_id] = text
        self.doc_lengths[doc_id] = len(tokens)
        self.collection_term_counts.update(counts)
        self.collection_length += len(tokens)
        self.doc_ids.append(doc_id)

    def doc_term_counts(self, doc_id: str) -> Counter:
        """Term counts for one document, computed on first request and
        cached. Raises KeyError with a clear message for an unknown
        doc_id (e.g. a typo, or a doc_id from the wrong corpus)."""
        if doc_id not in self.doc_texts:
            raise KeyError(f"doc_id {doc_id!r} was not in the corpus passed to prepare()")
        if doc_id not in self._term_counts_cache:
            self._term_counts_cache[doc_id] = Counter(self.tokenizer.tokenize(self.doc_texts[doc_id]))
        return self._term_counts_cache[doc_id]

    def collection_prob(self, term: str) -> float:
        """P(term | C), the background/collection language model used by
        both smoothing methods in Section 3.1. Returns 0.0 for an
        out-of-vocabulary term -- callers doing log-probability scoring
        must handle that (e.g. by flooring with a small epsilon), since
        log(0) is undefined."""
        if self.collection_length == 0:
            return 0.0
        return self.collection_term_counts.get(term, 0) / self.collection_length

    @classmethod
    def from_corpus(cls, corpus: List[tuple]) -> "CollectionStats":
        stats = cls()
        for doc_id, text in corpus:
            stats.add_document(doc_id, text)
        return stats


def dirichlet_smoothed_log_prob(term_count: int, doc_length: int, p_collection: float, mu: float) -> float:
    """log P(term | D) under Dirichlet-prior smoothing (assignment Section
    3.1): (c(term, D) + mu * P(term | C)) / (|D| + mu). Returns a very
    negative (not literally -inf) number if the numerator is 0, so a
    query-likelihood score built by summing this over query terms stays a
    finite, comparable float instead of collapsing to -inf on any single
    OOV term."""
    import math
    numerator = term_count + mu * p_collection
    denominator = doc_length + mu
    if denominator <= 0 or numerator <= 0:
        return -50.0  # floor, not -inf -- see docstring
    return math.log(numerator / denominator)


def jelinek_mercer_smoothed_log_prob(term_count: int, doc_length: int, p_collection: float, lam: float) -> float:
    """log P(term | D) under Jelinek-Mercer smoothing (assignment Section
    3.1): (1 - lam) * c(term, D)/|D| + lam * P(term | C). Same -50.0 floor
    convention as dirichlet_smoothed_log_prob() above, for the same reason."""
    import math
    doc_ml = term_count / doc_length if doc_length > 0 else 0.0
    prob = (1 - lam) * doc_ml + lam * p_collection
    if prob <= 0:
        return -50.0
    return math.log(prob)
