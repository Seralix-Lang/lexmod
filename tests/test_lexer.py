"""
The lexer: malformed rules, tokenizing, combining with the operators, equality, copying and pickling.
"""
import copy
import pickle

import pytest

from helpers import K, hook, raises
from lexmod.rules.lexer import Lexer
from lexmod.rules.lexicogrammar import Grammar, Lexicon


def make(malformed: K = K.C) -> Lexer[K, str]:
    lexer = Lexer[K, str]()
    lexer.skip(r"\s+")
    lexer.rule(r"[0-9]+", K.A)
    lexer.malformed.rule(r".", malformed)
    return lexer


def other() -> Lexer[K, str]:
    lexer = Lexer[K, str]()
    lexer.rule(r"[a-z]+", K.B)
    lexer.malformed.rule(r"\?", K.A, rank=1)
    return lexer


def tokens(lexer: Lexer[K, str], src: str) -> list[tuple[str, str]]:
    return [(token.type.name, token.data) for token in lexer.tokenize(src)]


def test_malformed_rules_make_tokens_where_nothing_matches():
    assert tokens(make(), "12 ?") == [("A", "12"), ("C", "?")]


def test_malformed_needs_rules_and_follows_the_pattern_type():
    raises(RuntimeError, lambda: Lexer[K, str]().malformed)
    lexer = make()
    del lexer[r"\s+"], lexer[r"[0-9]+"]
    lexer._malformed.clear()
    lexer.rule(rb"a", K.A)
    lexer.malformed.rule(rb".", K.C)
    assert lexer.cls is bytes


def test_tokenize_errors():
    raises(RuntimeError, Lexer[K, str]().tokenize, "x", contains="no rules")
    raises(TypeError, make().tokenize, b"x", contains="str source")


def test_or_combines_malformed_rules_of_lexers():
    a, b = make(), other()
    c = a | b
    assert isinstance(c, Lexer) and len(c) == 3 and len(c.malformed) == 2
    assert len(a.malformed) == 1 and len(b.malformed) == 1
    assert tokens(c, "ab ?") == [("B", "ab"), ("A", "?")]
    assert len((other() | make()).malformed) == 2


def test_or_with_a_lexicon_keeps_the_malformed_rules():
    plain = Grammar[K, str]()
    plain.rule(r"[a-z]+", K.B)
    for lexicon in (plain, plain.freeze()):
        c = make() | lexicon
        assert isinstance(c, Lexer) and len(c) == 3 and len(c.malformed) == 1
    lexer = Lexer[K, str]()
    lexer.rule(r"[a-z]+", K.B)
    assert len((make() | lexer).malformed) == 1
    assert len((lexer | make()).malformed) == 1


def test_and_keeps_the_malformed_rules_both_have():
    assert len((make() & make()).malformed) == 1
    bare = Lexer[K, str]()
    bare.skip(r"\s+")
    bare.rule(r"[0-9]+", K.A)
    c = make() & bare
    assert isinstance(c, Lexer) and len(c) == 2 and len(c.malformed) == 0
    assert len((make() & make().freeze()).malformed) == 1
    different = make(K.B)
    raises(ValueError, lambda: make() & different, contains="another rule or rank")


def test_in_place_or_changes_nothing_if_it_raises():
    lexer = make()
    malformed = lexer.malformed
    lexer |= other()
    assert len(lexer) == 3 and lexer.malformed is malformed and len(malformed) == 2
    by = Lexer[K, bytes]()
    by.rule(rb"a", K.B)
    by.malformed.rule(rb".", K.C)
    lexer = make()
    with pytest.raises(TypeError):
        lexer |= by
    assert (len(lexer), len(lexer.malformed)) == (2, 1)


def test_in_place_and_changes_nothing_if_it_raises():
    lexer = make()
    malformed = lexer.malformed
    lexer &= make()
    assert len(lexer) == 2 and lexer.malformed is malformed and len(malformed) == 1
    lexer &= lexer.freeze()
    assert len(lexer.malformed) == 1
    bare = Lexer[K, str]()
    bare.skip(r"\s+")
    bare.rule(r"[0-9]+", K.A)
    lexer &= bare
    assert lexer.malformed is malformed and len(malformed) == 0
    lexer = make()
    different = make(K.B)
    with pytest.raises(ValueError):
        lexer &= different
    assert (len(lexer), len(lexer.malformed)) == (2, 1)


def test_operators_refuse_what_is_not_a_lexicon():
    lexer = make()
    for operator in (lexer.__or__, lexer.__and__, lexer.__ior__, lexer.__iand__):
        assert operator(5) is NotImplemented


def test_equality_compares_the_malformed_rules_too():
    assert make() == make()
    assert make() != make(K.B)
    changed = make()
    changed.malformed.rerank(r".", rank=3)
    assert make() != changed
    rerank = make()
    rerank.rerank(r"[0-9]+", rank=1)
    assert make() != rerank
    bare = Lexer[K, str]()
    bare.skip(r"\s+")
    bare.rule(r"[0-9]+", K.A)
    assert make() != bare and bare != make()
    bare.malformed.rule(r".", K.C)
    assert make() == bare
    assert Lexer[K, str]() == Lexer[K, str]()


def test_a_lexer_is_not_equal_to_what_is_not_a_lexer():
    lexer = make()
    for plain in (lexer.freeze(), lexer.unfreeze()):
        assert lexer != plain and plain != lexer
    assert (lexer == 5) is False and (lexer == {}) is False and lexer != None  # noqa: E711
    assert isinstance(lexer.freeze(), Lexicon) and type(lexer.unfreeze()) is Grammar


def test_copies_have_their_own_malformed_rules():
    lexer = make()
    for clone in (copy.copy(lexer), copy.deepcopy(lexer)):
        assert clone == lexer and clone.malformed is not lexer.malformed
        clone.malformed.rule(r"x", K.B)
        assert len(lexer.malformed) == 1


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_keeps_the_malformed_rules_and_the_hooks(protocol: int):
    lexer = Lexer[K, str]()
    lexer.rule(r"[0-9]+", K.A, on_match=hook)
    lexer.malformed.rule(r".", K.B)
    clone = pickle.loads(pickle.dumps(lexer, protocol))
    assert isinstance(clone, Lexer) and clone == lexer and clone.malformed is not lexer.malformed
    assert tokens(clone, "1?") == tokens(lexer, "1?") == [("C", "1"), ("B", "?")]
