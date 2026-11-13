"""Run with:  python -m pytest tests -q     (from the project folder)"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import sign_mapper as sm            # noqa: E402
from src import text_processor as tp          # noqa: E402

FILES = """
ISLRTC/English/GO.mp4 ISLRTC/English/WHERE.mp4 ISLRTC/English/YOU.mp4 ISLRTC/English/YOUR.mp4
ISLRTC/English/NAME.mp4 ISLRTC/English/WHAT.mp4 ISLRTC/English/ME.mp4 ISLRTC/English/MY.mp4
ISLRTC/English/HOME_HOUSE.mp4 ISLRTC/English/THANK_YOU.mp4 ISLRTC/English/GOOD_MORNING.mp4
ISLRTC/English/COLOUR.mp4 ISLRTC/English/LIKE.mp4 ISLRTC/English/MAKE.mp4 ISLRTC/English/RUN.mp4
ISLRTC/English/CHILD.mp4 ISLRTC/English/Eating.mp4 ISLRTC/English/HELP.mp4 ISLRTC/English/START.mp4
ISLRTC/English/LARGE.mp4 ISLRTC/English/UNDERSTAND.mp4 ISLRTC/English/NO.mp4 ISLRTC/English/NOT.mp4
ISLRTC/English/STUDY.mp4 ISLRTC/English/HAPPY.mp4 ISLRTC/English/SCHOOL.mp4 ISLRTC/English/FRIEND.mp4
ISLRTC/English/COME.mp4 ISLRTC/English/BOOK.mp4 ISLRTC/English/MOTHER.mp4 ISLRTC/English/FATHER.mp4
ISLRTC/Hindi/GO.mp4 ISLRTC/Hindi/NAME.mp4
Yunikee 1/English/HELLO.mp4 Yunikee 1/English/PLEASE.mp4 Yunikee 1/English/SLOW.mp4
Yunikee 1/English/SIGN.mp4 Yunikee 1/English/WANT.mp4 Yunikee 1/English/WATER.mp4
"""
LETTERS = [f"Alphabet/{c}.mp4" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    root = tmp_path_factory.mktemp("dataset")
    for rel in FILES.replace("\n", " ").replace("Yunikee 1", "Yunikee_1").split() + LETTERS:
        p = root / rel.replace("Yunikee_1", "Yunikee 1")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    (root / "Alphabet" / "A.mp3").write_bytes(b"audio")        # audio must never become a clip
    return sm.ClipIndex(root)


def gloss(index, text, **kw):
    return sm.analyse_sentence(text, index, sm.load_aliases(), **kw)


def test_audio_is_ignored(index):
    assert not any(e.path.suffix == ".mp3" for e in index.entries)


def test_going_finds_go(index):
    g, rep = gloss(index, "Where are you going?")
    assert g == ["WHERE", "YOU", "GO"]
    assert [r for r in rep if r["word"] == "going"][0]["how"] == "lemma"


def test_irregular_forms_need_no_code(index):
    assert gloss(index, "I went")[0] == ["ME", "GO"]          # "I" must not become the letter clip I
    assert "COME" in gloss(index, "She came")[0]


def test_vocabulary_guided_spelling_rules(index):
    assert gloss(index, "making")[0] == ["MAKE"]
    assert gloss(index, "running")[0] == ["RUN"]
    assert gloss(index, "children")[0] == ["CHILD"]
    assert gloss(index, "studies")[0] == ["STUDY"]


def test_clip_is_inflected_but_sentence_is_base_form(index):
    assert gloss(index, "eat")[0] == ["EATING"]


def test_multiword_clip_and_phrase(index):
    assert gloss(index, "Thank you")[0] == ["THANK_YOU"]
    assert gloss(index, "good morning")[0] == ["GOOD_MORNING"]

    g, rep = gloss(index, "my home")
    assert g == ["MY"]

    home = next(r for r in rep if r["word"] == "home")
    assert home["how"] == "suggestion"
    assert home["review"] is True
    assert "HOME_HOUSE" in home["alternatives"]

def test_spelling_variant(index):
    g, rep = gloss(index, "colors")

    assert g == []
    assert rep[0]["how"] == "suggestion"
    assert rep[0]["review"] is True
    assert "COLOUR" in rep[0]["alternatives"]


def test_names_are_fingerspelled(index):
    g, rep = gloss(index, "My name is Priya")
    assert g == ["MY", "NAME", "P", "R", "I", "Y", "A"]
    g2, _ = gloss(index, "my name is priya")          # lower-case: found by the 'name is' marker
    assert g2 == g


def test_missing_word_is_reported_not_guessed(index):
    g, rep = gloss(index, "banana")
    assert g == [] and rep[0]["how"] == "missing"


def test_function_words_dropped(index):
    g, rep = gloss(index, "What is your name?")
    assert g == ["WHAT", "YOUR", "NAME"]


def test_negation_kept(index):
    assert gloss(index, "I don't understand")[0] == ["ME", "NOT", "UNDERSTAND"]


@pytest.mark.skipif(not tp.HAS_WORDNET, reason="WordNet not installed")
def test_synonym_is_flagged_for_review(index):
    g, rep = gloss(index, "begin")

    assert g == []
    assert rep[0]["how"] == "suggestion"
    assert rep[0]["review"] is True
    assert "START" in rep[0]["alternatives"]

def test_standalone_alphabet_letters_are_not_dropped(index):
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        glosses, report = gloss(index, letter)
        assert glosses == [letter], f"{letter} was not mapped correctly"
        assert report[0]["how"] == "exact"


def test_function_word_a_still_dropped_without_alphabet_clip(tmp_path):
    root = tmp_path / "no_alphabet"
    root.mkdir()
    (root / "BOOK.mp4").write_bytes(b"x")

    index = sm.ClipIndex(root)
    glosses, report = gloss(index, "a book")

    assert glosses == ["BOOK"]
    assert report[0]["how"] == "dropped"