"""Text normalisation and lemmatisation for the ISL text-to-sign pipeline.

Nothing here is written per word. Base forms come from three general sources:
  1. WordNet (optional: pip install nltk, then python -m nltk.downloader wordnet omw-1.4)
  2. a small table of irregular English forms (went -> go, children -> child, ...)
  3. suffix rules (-ing, -ed, -es, -s, -ies, -er, -est, -ly) that only PROPOSE candidates;
     the caller decides by checking which candidate really exists in the sign vocabulary.
"""
import re

try:                                    # optional dependency
    from nltk.corpus import wordnet as _wn
    _wn.ensure_loaded()
except Exception:                       # not installed, or data not downloaded
    _wn = None

HAS_WORDNET = _wn is not None

# Function words that ISL does not sign as separate items (silently dropped).
STOP_WORDS = {
    "is", "am", "are", "was", "were", "be", "been", "being",
    "the", "a", "an", "at", "do", "does", "did", "to", "of", "can",
}
# Words that carry meaning if a clip exists but are skipped (not reported as errors) if not.
OPTIONAL_WORDS = {"will", "would", "could", "should", "shall", "may", "might", "must",
                  "just", "also", "then", "so"}

_IRREGULAR_VERBS = """
went gone going goes=go; was were been being am is are=be; had has having=have;
did done doing does=do; made making=make; took taken taking=take; saw seen seeing=see;
came coming=come; ate eaten eating=eat; gave given giving=give; got gotten getting=get;
knew known knowing=know; told telling=tell; said saying=say; thought thinking=think;
found finding=find; left leaving=leave; felt feeling=feel; kept keeping=keep;
bought buying=buy; brought bringing=bring; taught teaching=teach; ran running=run;
wrote written writing=write; spoke spoken speaking=speak; sat sitting=sit;
stood standing=stand; understood understanding=understand; began begun beginning=begin;
drank drunk drinking=drink; slept sleeping=sleep; met meeting=meet; paid paying=pay;
sold selling=sell; sent sending=send; built building=build; lost losing=lose;
won winning=win; drove driven driving=drive; rode ridden riding=ride; sang sung singing=sing;
swam swum swimming=swim; wore worn wearing=wear; chose chosen choosing=choose;
forgot forgotten forgetting=forget; fell fallen falling=fall; grew grown growing=grow;
flew flown flying=fly; heard hearing=hear; held holding=hold; lent lending=lend;
lay lain lying=lie; led leading=lead; meant meaning=mean; rose risen rising=rise;
shook shaken shaking=shake; shut shutting=shut; slid sliding=slide; stole stolen stealing=steal;
threw thrown throwing=throw; woke woken waking=wake; wept weeping=weep; hid hidden hiding=hide
"""
_IRREGULAR_NOUNS = {
    "children": "child", "men": "man", "women": "woman", "people": "person", "feet": "foot",
    "teeth": "tooth", "mice": "mouse", "geese": "goose", "lives": "life", "wives": "wife",
    "knives": "knife", "leaves": "leaf", "halves": "half", "shelves": "shelf",
}
_IRREGULAR_ADJ = {"better": "good", "best": "good", "worse": "bad", "worst": "bad",
                  "more": "much", "most": "much", "less": "little", "least": "little"}

IRREGULAR = dict(_IRREGULAR_NOUNS)
IRREGULAR.update(_IRREGULAR_ADJ)
for _group in _IRREGULAR_VERBS.replace("\n", " ").split(";"):
    _left, _, _base = _group.strip().rpartition("=")
    for _form in _left.split():
        IRREGULAR[_form] = _base
del _group, _left, _base, _form

_CONTRACTION_RULES = [
    (r"\b(what|who|where|when|how|that|it|he|she|there|here|let)'s\b", r"\1 is"),
    (r"\bcan't\b", "can not"), (r"\bwon't\b", "will not"), (r"n't\b", " not"),
    (r"'re\b", " are"), (r"'m\b", " am"), (r"'ll\b", " will"), (r"'ve\b", " have"),
    (r"'d\b", " would"), (r"'s\b", ""),
]


def normalize_text(text):
    """Lower-case, expand contractions, strip punctuation."""
    text = text.replace("’", "'").lower()
    for pattern, replacement in _CONTRACTION_RULES:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    """Return [(word, looks_like_a_name)] from the ORIGINAL text.
    A capitalised word that is not at the start of a sentence is probably a name."""
    original = text.replace("’", "'")
    original = re.sub(r"(?i)\b(what|who|where|when|how|that|it|he|she|there|here|let)'s\b", r"\1 is", original)
    original = re.sub(r"(?i)can't", "can not", original)
    original = re.sub(r"(?i)won't", "will not", original)
    original = re.sub(r"(?i)n't\b", " not", original)
    original = re.sub(r"(?i)'re\b", " are", original)
    original = re.sub(r"(?i)'m\b", " am", original)
    original = re.sub(r"(?i)'ll\b", " will", original)
    original = re.sub(r"(?i)'ve\b", " have", original)
    original = re.sub(r"(?i)'d\b", " would", original)
    original = re.sub(r"'s\b", "", original)
    out = []
    for match in re.finditer(r"[A-Za-z0-9]+", original):
        before = original[: match.start()].rstrip()
        sentence_start = before == "" or before[-1] in ".?!"
        word = match.group()
        out.append((word, (not sentence_start) and word[:1].isupper() and not word.isupper()))
    return out


def _rule_candidates(w):
    """Plausible base forms from suffix rules. These are guesses, not answers."""
    out = []

    def add(x):
        if len(x) >= 2 and x != w and x not in out:
            out.append(x)

    def cvc(stem):                      # consonant-vowel-consonant: hat -> hate, not walk -> walke
        v = "aeiou"
        return (len(stem) >= 3 and stem[-1] not in v + "wxy" and stem[-2] in v and stem[-3] not in v)

    if w.endswith("ies") and len(w) > 4:
        add(w[:-3] + "y")
    if w.endswith("ied") and len(w) > 4:
        add(w[:-3] + "y")
    if w.endswith("ily") and len(w) > 5:
        add(w[:-3] + "y")
    for suffix in ("ing", "ed"):
        if w.endswith(suffix) and len(w) > len(suffix) + 2:
            stem = w[: -len(suffix)]
            forms = [stem + "e", stem] if cvc(stem) else [stem, stem + "e"]
            for f in forms:
                add(f)
            if len(stem) > 2 and stem[-1] == stem[-2]:
                add(stem[:-1])          # running -> run
    for suffix in ("est", "er"):
        if w.endswith(suffix) and len(w) > len(suffix) + 2:
            stem = w[: -len(suffix)]
            add(stem)
            add(stem + "e")
            if len(stem) > 2 and stem[-1] == stem[-2]:
                add(stem[:-1])
    if w.endswith("es") and len(w) > 3:
        add(w[:-2])
        add(w[:-1])
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        add(w[:-1])
    if w.endswith("ly") and len(w) > 4:
        add(w[:-2])
    return out


def lemma_candidates(word):
    """Ordered candidate base forms for `word` (the word itself is NOT included)."""
    w = word.lower()
    out = []

    def add(x):
        if x and x != w and x not in out:
            out.append(x)

    if w in IRREGULAR:
        add(IRREGULAR[w])
    if _wn is not None:
        for pos in ("v", "n", "a", "r"):
            add(_wn.morphy(w, pos))
    for candidate in _rule_candidates(w):
        if _wn is None or _wn.synsets(candidate):      # with WordNet, keep only real words
            add(candidate)
    return out


def synonyms(word, limit=20):
    """WordNet synonyms ordered by how common they are. Empty if WordNet is unavailable.
    Synonyms can change meaning (bank = river bank / money bank): treat as suggestions."""
    if _wn is None:
        return []
    w = word.lower()
    score = {}
    for synset in _wn.synsets(w):
        for lemma in synset.lemmas():
            name = lemma.name().lower().replace("_", " ")
            if name != w:
                score[name] = score.get(name, 0) + lemma.count() + 1
    return [name for name, _ in sorted(score.items(), key=lambda kv: -kv[1])][:limit]
