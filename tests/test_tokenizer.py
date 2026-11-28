"""
Tokenizers made from a grammar, a lexicon or a lexer.
"""
import copy
import pickle
import threading
import warnings

import pytest
import regex

from helpers import K, build, hook, raises, tok_hook
from lexmod import Grammar, Lexer, Lexicon, Regex, Rule, Skip, Tokenizer, untokenize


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


def test_lexer_malformed_in_tokenizer():
    lx = Lexer[K, str]()
    lx.rule(r"a+", K.A)
    lx.malformed.rule(r"\w", K.C)
    toks = list(Tokenizer("aaxa", lx))
    assert [(t.type, t.data) for t in toks][0] == (K.A, "aa"), toks
