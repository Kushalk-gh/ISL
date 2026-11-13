"""Pick sign clips for any sentence without per-word code.

Strategy per word:
  exact -> alias -> lemma -> suggestion (token/spelling/synonym) -> fingerspell (names) -> missing
Uncertain token, spelling and synonym matches are suggestions, never automatic glosses.
Phrases such as THANK_YOU or GOOD_MORNING are tried first (longest first).
"""
import difflib
import json
import re
from pathlib import Path
from src.catalogue import get_video_paths

try:
    from src import text_processor as tp
except ImportError:                      # allows `python src/sign_mapper.py`
    import text_processor as tp

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"
}

# Only function-like words that CANNOT be found by spelling need aliases (data, not logic).
# Extend or override in data/gloss_aliases.json: {"word": ["GLOSS", "ANOTHER_GLOSS"]}.
DEFAULT_ALIASES = {
    "i": ["ME", "I", "I_ME"], "me": ["ME", "I_ME"], "my": ["MY", "ME"], "mine": ["MY", "ME"],
    "myself": ["ME", "MYSELF"], "we": ["WE", "US"], "us": ["WE", "US"], "our": ["OUR", "WE"],
    "you": ["YOU", "YOUR"], "your": ["YOUR", "YOU"], "yours": ["YOUR", "YOU"],
    "he": ["HE", "HIM"], "him": ["HE", "HIM"], "his": ["HIS", "HE"],
    "she": ["SHE", "HER"], "her": ["HER", "SHE"], "they": ["THEY", "THEM"], "them": ["THEY", "THEM"],
    "mom": ["MOTHER", "MOM"], "mum": ["MOTHER"], "mommy": ["MOTHER"],
    "dad": ["FATHER", "DAD"], "daddy": ["FATHER"], "hi": ["HELLO", "HI"], "thanks": ["THANK_YOU", "THANK"],
    "okay": ["OK", "OKAY"], "ok": ["OK", "OKAY"],
}


def key(text):
    """Comparison key: upper-case letters and digits only (HOME_HOUSE == home house)."""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def gloss_label(stem):
    return re.sub(r"[^A-Z0-9]+", "_", stem.upper()).strip("_")


def load_aliases(path=None):
    """Built-in aliases merged with an optional JSON file (the file wins)."""
    aliases = {k: list(v) for k, v in DEFAULT_ALIASES.items()}
    if path and Path(path).exists():
        try:
            for word, glosses in json.loads(Path(path).read_text(encoding="utf-8")).items():
                if word.startswith("_"):
                    continue
                aliases[word.lower()] = [glosses] if isinstance(glosses, str) else list(glosses)
        except Exception:
            pass
    return aliases


class ClipEntry:
    __slots__ = ("path", "stem", "key", "tokens", "collection", "lang", "gloss")

    def __init__(self, path, root):
        self.path = Path(path)
        self.stem = self.path.stem
        self.key = key(self.stem)
        self.gloss = gloss_label(self.stem)
        self.tokens = [key(t) for t in re.split(r"[^A-Za-z0-9]+", self.stem) if t]
        try:
            relative_parts = self.path.relative_to(Path(root).resolve()).parts
            parts = [part.lower() for part in relative_parts[:-1]]
            self.collection = parts[0] if parts else ""
        except ValueError:
            # Catalogue videos may live outside dataset_dir (for example,
            # output/drive_cache). Keep indexing them instead of crashing.
            parts = [part.lower() for part in self.path.parent.parts]
            self.collection = self.path.parent.name.lower()

        self.lang = "hi" if any("hindi" in part for part in parts) else (
            "en" if any("english" in part for part in parts) else ""
        )



class ClipIndex:
    """Vocabulary built from registered video paths."""

    def __init__(self, dataset_dir=None, extensions=VIDEO_EXTENSIONS, video_paths=None):
        self.root = Path(dataset_dir).resolve() if dataset_dir else Path.cwd().resolve()
        self.entries = []

        if video_paths is not None:
            paths = [Path(p).resolve() for p in video_paths]
        else:
            paths = (
                p.resolve()
                for p in self.root.rglob("*")
                if p.is_file() and p.suffix.lower() in extensions
            ) if self.root.exists() else []

        for p in sorted(paths, key=lambda item: str(item).lower()):
            if not p.is_file() or p.suffix.lower() not in extensions:
                continue

            try:
                p.relative_to(self.root)
            except ValueError:
                # Support catalogue paths outside the dataset root.
                pass

            self.entries.append(ClipEntry(p, self.root))

        self.by_key, self.by_token, self.lemma_map = {}, {}, {}

        for e in self.entries:
            if not e.key:
                continue

            self.by_key.setdefault(e.key, []).append(e)

            if len(e.tokens) > 1:
                for t in set(e.tokens):
                    self.by_token.setdefault(t, []).append(e)
            else:
                for cand in tp.lemma_candidates(e.stem)[:3]:
                    self.lemma_map.setdefault(key(cand), set()).add(e.key)

        self.letters = {
            k for k in self.by_key if len(k) == 1 and k.isalpha()
        }

    def __len__(self):
        return len(self.entries)

    def clips_for(self, k):
        return self.by_key.get(k, [])


def _result(word, gloss="", how="missing", confidence=0.0, clips=0, note="", alternatives=None):
    return {"word": word, "gloss": gloss, "how": how, "confidence": confidence, "clips": clips,
            "note": note, "alternatives": alternatives or [], "review": 0 < confidence < 0.8 or how == "missing"}


def _pick(index, k):
    entries = index.clips_for(k)
    return (entries[0].gloss, len(entries)) if entries else (None, 0)


def match_word(word, index, aliases, is_name=False, fingerspell_unknown=False):
    w = word.lower()
    cands = tp.lemma_candidates(w)

    # 0. one-letter words ("I") collide with alphabet clips (I.mp4 = the letter I),
    #    so an alias such as I -> ME must win over the letter clip.
    if len(w) == 1:
        for alias in aliases.get(w, []):
            gloss, n = _pick(index, key(alias))
            if gloss and key(alias) != key(w):
                return _result(word, gloss, "alias", 0.95, n, f"{word} -> {gloss}")
    # 1. exact filename
    gloss, n = _pick(index, key(w))
    if gloss:
        return _result(word, gloss, "exact", 1.0, n)
    # 2. alias (data table, e.g. my -> ME)
    for alias in aliases.get(w, []):
        gloss, n = _pick(index, key(alias))
        if gloss:
            return _result(word, gloss, "alias", 0.95, n, f"{word} -> {gloss}")
    # 3. lemma: going -> GO, children -> CHILD
    for cand in cands:
        gloss, n = _pick(index, key(cand))
        if gloss:
            return _result(word, gloss, "lemma", 0.9, n, f"{word} -> {cand}")
    # 3b. the clip itself is inflected (Eating.mp4) while the sentence word is the base form
    for cand in [w] + cands:
        keys = index.lemma_map.get(key(cand))
        if keys:
            gloss, n = _pick(index, sorted(keys)[0])
            return _result(word, gloss, "lemma", 0.88, n, f"{word} ~ {gloss}")
    # 4. Token, spelling and synonym matches are suggestions only.
    # A token inside a descriptive filename can be contextually unrelated
    # (e.g. "make" inside "ATONE_MAKE_AMENDS"). Never auto-select it.
    token_suggestions = []
    for cand in [w] + cands:
        entries = index.by_token.get(key(cand), [])
        for entry in entries:
            if entry.gloss not in token_suggestions:
                token_suggestions.append(entry.gloss)
            if len(token_suggestions) >= 3:
                break
        if len(token_suggestions) >= 3:
            break
    if token_suggestions:
        return _result(
            word, "", "suggestion", 0.55, 0,
            "word appears inside a descriptive filename; verify before using",
            token_suggestions,
        )

    # Close spelling can be useful, but it is not reliable enough to select a sign.
    fuzzy_suggestions = []
    for form in [w] + cands[:2]:
        if len(form) >= 4:
            close = difflib.get_close_matches(
                key(form), list(index.by_key), n=3, cutoff=0.84
            )
            for candidate_key in close:
                candidate_entries = index.by_key.get(candidate_key, [])
                if candidate_entries:
                    label = candidate_entries[0].gloss
                    if label not in fuzzy_suggestions:
                        fuzzy_suggestions.append(label)
    if fuzzy_suggestions:
        return _result(
            word, "", "suggestion", 0.55, 0,
            "similar spelling only; verify that this is the intended sign",
            fuzzy_suggestions[:3],
        )

    # WordNet synonyms can change meaning. Show them only as suggestions.
    synonym_suggestions = []
    for base in [w] + cands[:2]:
        for syn in tp.synonyms(base):
            gloss, _ = _pick(index, key(syn))
            if gloss and gloss not in synonym_suggestions:
                synonym_suggestions.append(gloss)
            if len(synonym_suggestions) >= 3:
                break
        if len(synonym_suggestions) >= 3:
            break
    if synonym_suggestions:
        return _result(
            word, "", "suggestion", 0.5, 0,
            "possible synonym; confirm the meaning before using",
            synonym_suggestions,
        )
    # 7. fingerspell names (and other unknown words if asked)
    if (is_name or fingerspell_unknown) and w.isalpha() and all(c.upper() in index.letters for c in w):
        return _result(word, " ".join(c.upper() for c in w), "fingerspell", 0.5, len(w),
                       "no sign clip: spelled letter by letter")
    if w in tp.OPTIONAL_WORDS:
        return _result(word, "", "skipped", 0.0, 0, "no clip; skipped")
    return _result(word, "", "missing", 0.0, 0, "no matching clip in the dataset",
                   difflib.get_close_matches(key(w), list(index.by_key), n=3, cutoff=0.6))


def analyse_sentence(text, index, aliases=None, fingerspell_unknown=False):
    """Return (gloss_list, report_rows). gloss_list is ready for the existing pipeline."""
    aliases = aliases if aliases is not None else load_aliases()
    words = tp.tokenize(text)

    # Prioritize alphabet clips when the entire input is one standalone letter.
    if len(words) == 1:
        word = words[0][0]
        letter = key(word)
        if len(letter) == 1 and letter in index.letters:
            entries = index.clips_for(letter)
            return [entries[0].gloss], [
                _result(word, entries[0].gloss, "exact", 1.0, len(entries))
            ]

    glosses, report = [], []
    i = 0
    while i < len(words):
        # phrases first: THANK_YOU, GOOD_MORNING (longest match wins)
        matched = False
        for n in (3, 2):
            if i + n > len(words):
                continue
            chunk = [w for w, _ in words[i:i + n]]
            variants = {key("".join(chunk))}
            lem = [(tp.lemma_candidates(w) or [w.lower()])[0] for w in chunk]
            variants.add(key("".join(lem)))
            for v in variants:
                entries = [e for e in index.clips_for(v) if len(e.tokens) > 1]
                if entries:
                    glosses.append(entries[0].gloss)
                    report.append(_result(" ".join(chunk), entries[0].gloss, "phrase", 1.0,
                                          len(index.clips_for(v)), f"{n}-word sign"))
                    i += n
                    matched = True
                    break
            if matched:
                break
        if matched:
            continue

        word, looks_like_name = words[i]
        prev = [w.lower() for w, _ in words[max(0, i - 2):i]]
        after_name_marker = prev[-2:] == ["name", "is"] or (prev and prev[-1] in ("called", "named"))
        is_name = looks_like_name or bool(after_name_marker)
        if (
            word.lower() in tp.STOP_WORDS
            and key(word) not in index.letters
            and not (word.lower() in aliases and key(word) in index.by_key)
        ):
            report.append(_result(word, "", "dropped", 0.0, 0, "function word (not signed in ISL)"))
            i += 1
            continue
        result = match_word(word, index, aliases, is_name, fingerspell_unknown)
        report.append(result)
        if result["gloss"]:
            glosses.extend(result["gloss"].split())
        i += 1
    return glosses, report


def format_report(report):
    icons = {"exact": "✓", "alias": "✓", "lemma": "✓", "token": "✓", "phrase": "✓",
             "synonym": "⚠", "fuzzy": "⚠", "fingerspell": "⚠", "missing": "✗", "dropped": "·", "skipped": "·"}
    lines = []
    for r in report:
        lines.append(f"{icons.get(r['how'], '?')} {r['word']:<14} -> {(r['gloss'] or '—'):<16} "
                     f"{r['how']:<11} {r['note']}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Show which clips a sentence would use.")
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--text", required=True)
    parser.add_argument("--aliases", default="data/gloss_aliases.json")
    args = parser.parse_args()
    idx = ClipIndex(args.dataset)
    print(f"{len(idx)} clips indexed | WordNet: {'yes' if tp.HAS_WORDNET else 'no (pip install nltk for synonyms)'}")
    gl, rep = analyse_sentence(args.text, idx, load_aliases(args.aliases))
    print(format_report(rep))
    print("\nGloss sequence:", " ".join(gl))
