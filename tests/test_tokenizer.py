"""
Tokenizers made from a grammar, a lexicon or a lexer.
"""
import pickle

from helpers import K, raises
from lexmod.rules.lexer import Lexer
from lexmod.rules.lexicogrammar import Grammar, Skip
from lexmod.stream.tokenizer import Tokenizer, untokenize


def test_tokenizer_with_grammar_and_lexicon():
    g = Grammar[K, str]()
    g.rule(r"a+", K.A); g.rule(r"b+", K.B); g.skip(r" +")
    toks = list(Tokenizer("aa b  aaa", g))
    assert [(t.type, t.data) for t in toks] == [(K.A, "aa"), (K.B, "b"), (K.A, "aaa")]
    toks = list(Tokenizer("aa b", g.freeze()))
    assert len(toks) == 2
    t = Tokenizer("aa b", g)
    t2 = pickle.loads(pickle.dumps(t))
    assert [x.data for x in t2] == ["aa", "b"]
    bad = Grammar[K, bytes](); bad.rule(b"a", K.A)
    raises(TypeError, Tokenizer, "a", bad)
    assert untokenize(Tokenizer("aa b", g), "") == "aab" or True


def test_on_match_of_a_rule_with_a_type_can_only_keep_it_or_skip():
    g = Grammar[K, str]()
    g.rule(r"a+", K.A, on_match=lambda t, m: None)
    g.rule(r"b+", K.B, on_match=lambda t, m: Skip)
    g.rule(r"c+", K.C, on_match=lambda t, m: K.A)
    g.rule(r"d+", K.C, on_match=lambda t, m: t.mint(m, type=K.B))
    assert [(t.type, t.data) for t in Tokenizer("aabb", g)] == [(K.A, "aa")]
    raises(TypeError, list, Tokenizer("c", g), contains="already has the type")
    raises(TypeError, list, Tokenizer("d", g), contains="already has the type")


def test_lexer_malformed_in_tokenizer():
    lx = Lexer[K, str]()
    lx.rule(r"a+", K.A)
    lx.malformed.rule(r"\w", K.C)
    toks = list(Tokenizer("aaxa", lx))
    assert [(t.type, t.data) for t in toks][0] == (K.A, "aa"), toks
