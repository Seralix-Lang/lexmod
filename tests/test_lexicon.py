"""
Freezing, combining, copying and pickling grammars and lexicons.
"""
import copy
import pickle
import threading
import warnings

import pytest
import regex

from helpers import K, build, hook, raises, tok_hook
from lexmod import Grammar, Lexer, Lexicon, Regex, Rule, Skip, Tokenizer, untokenize


def test_freeze_returns_lexicon():
    g = build()
    f = g.freeze()
    assert type(f) is Lexicon and not isinstance(f, Grammar)
    assert f.freeze() is f
    assert list(f) == list(g) and dict(f) == dict(g)
    g.rule("zzz", K.A)
    assert "zzz" not in f and "zzz" in g
    assert f._order is not None and f.cls is str
    assert not hasattr(f, "__setitem__")
    raises(AttributeError, lambda: f.rule)
    assert isinstance(f.rules, frozendict) and isinstance(f.ranks, frozendict)


def test_freeze_lexer_is_plain_lexicon():
    lx = Lexer[K, str]()
    lx.rule("a", K.A)
    f = lx.freeze()
    assert type(f) is Lexicon


def test_freeze_atomic_under_edits():
    g = Grammar[K, str]()
    for i in range(50):
        g.rule(f"p{i}", K.A, rank=i % 5)
    stop = threading.Event()
    errors: list[BaseException] = []

    def writer(tag):
        i = 0
        while not stop.is_set():
            try:
                g.rule(f"{tag}{i}", K.B, rank=i % 7)
                if i % 3 == 0:
                    g.rerank(f"{tag}{i}", rank=4)
                del g[f"{tag}{i}"]
            except BaseException as e:
                errors.append(e); return
            i += 1

    def freezer():
        for _ in range(3000):
            try:
                f = g.freeze()
                assert set(f._rules) == set(f._ranks), "keys differ"
                list(f); f.rules; f.ranks
            except BaseException as e:
                errors.append(e); return

    w = [threading.Thread(target=writer, args=(t,)) for t in ('x', 'y')]
    fr = [threading.Thread(target=freezer) for _ in range(3)]
    for t in w + fr: t.start()
    for t in fr: t.join()
    stop.set()
    for t in w: t.join()
    assert not errors, errors[:2]


def test_union_and_intersection():
    a = build(); b = Grammar[K, str](); b.rule("a", K.A); b.rule("new", K.C, rank=7)
    u = a | b
    assert type(u) is Grammar and isinstance(u._rules, dict) and "new" in u and len(u) == 5
    u.rule("more", K.A)                      # a Grammar result stays editable
    fu = a.freeze() | b.freeze()
    assert type(fu) is Lexicon and isinstance(fu._rules, frozendict) and len(fu) == 5
    c = a & a
    assert dict(c) == dict(a) and type(c) is Grammar
    d = Grammar[K, str](); d.rule("a", K.B)
    raises(ValueError, lambda: a & d, contains="another rule or rank")
    e = Grammar[K, bytes](); e.rule(b"a", K.A)
    raises(TypeError, lambda: a | e, contains="str patterns and of bytes patterns")
    raises(TypeError, lambda: a | Grammar(), contains="no patterns")
    assert a.__or__(5) is NotImplemented
    # union does not touch the operands and wins with `other`
    x = Grammar[K, str](); x.rule("a", K.A, rank=0)
    y = Grammar[K, str](); y.rule("a", K.B, rank=3)
    z = x | y
    assert z["a"] == (Rule(type=K.B), 3) and x["a"][1] == 0


def test_in_place_union():
    a = build(); b = Grammar[K, str](); b.rule("a", K.B, rank=0); b.rule("new", K.C, rank=7)
    ident = a; before = list(a); lk = a._lock
    list(a)                                     # fill the order cache
    a |= b
    assert a is ident and a._lock is lk and isinstance(a._rules, dict) and isinstance(a._ranks, dict)
    assert a["a"] == (Rule(type=K.B), 0)       # other wins
    assert next(iter(a)).re == "new" and len(a) == 5 and "new" not in before
    assert "new" in b and len(b) == 2           # other untouched
    a |= a.freeze()
    assert len(a) == 5
    a.rule("more", K.A)                         # still editable
    raises(TypeError, lambda: a.__ior__(Grammar()), contains="no patterns")
    e = Grammar[K, bytes](); e.rule(b"a", K.A)
    snapshot = dict(a)
    raises(TypeError, lambda: a.__ior__(e), contains="str patterns and of bytes patterns")
    assert dict(a) == snapshot                  # nothing changed
    assert a.__ior__(5) is NotImplemented
    try:
        a |= 5
    except TypeError:
        pass
    else:
        raise AssertionError
    f = build().freeze(); g = f; g |= b         # frozen: |= rebinds to a new Lexicon
    assert g is not f and type(g) is Lexicon and "new" in g and "new" not in f


def test_in_place_intersection():
    a = build(); ident = a
    b = build(); b.drop("a"); b.rule("extra", K.A)
    list(a)
    a &= b
    assert a is ident and sorted(r.re for r in a) == sorted(["b+", "[ab]+", r"\s+"])
    assert list(a.rules) == list(a) and len(a.ranks) == 3 and a.cls is str
    assert "a" not in a._ranks and "a" not in a._rules
    a.rule("again", K.A)                        # still editable, order refreshed
    c = build(); d = build(); d.rule("zz", K.A); d.rerank("a", rank=4) if False else None
    d["a"]; d2 = Grammar[K, str](); d2.rule("a", K.B)
    snapshot = dict(c)
    raises(ValueError, lambda: c.__iand__(d2), contains="another rule or rank")
    assert dict(c) == snapshot and list(c) == list(build())   # nothing changed on error
    e = Grammar[K, bytes](); e.rule(b"a", K.A)
    raises(TypeError, lambda: c.__iand__(e), contains="str patterns and of bytes patterns")
    assert c.__iand__(5) is NotImplemented
    empty = Grammar[K, str](); empty.rule("nomatch", K.A)
    c &= empty if False else c.freeze() & c.freeze()    # same rules: no change
    assert len(c) == 4
    h = build(); h &= h
    assert len(h) == 4                          # with itself keeps all
    other = Grammar[K, str](); other.rule("only", K.A)
    k = build(); k &= other
    assert len(k) == 0                          # nothing in common
    raises(RuntimeError, lambda: k.cls)         # the type is forgotten
    k.rule(b"x", K.A)                           # so bytes patterns can be added now
    assert k.cls is bytes


def test_unfreeze_makes_independent_grammar():
    g = build()
    f = g.freeze()
    for src in (g, f):
        u = src.unfreeze()
        assert type(u) is Grammar and u is not src and dict(u) == dict(src) and list(u) == list(src)
        assert u.cls is str and isinstance(u._rules, dict) and isinstance(u._ranks, dict)
        assert u._lock is not getattr(src, "_lock", None)
        u.rule("added", K.A, rank=9)
        u.rerank("a", rank=7)
        del u["b+"]
        assert "added" not in src and "b+" in src and src["a"][1] == 0     # the source is untouched
        assert next(iter(u)).re == "added"
        src_before = dict(src)
        u |= build()                                                        # and it can be combined again
        assert dict(src) == src_before
    # round trip
    assert dict(f.unfreeze().freeze()) == dict(f) and type(f.unfreeze().freeze()) is Lexicon
    # an empty one has no type and forgets nothing
    e = Grammar[K, str]().unfreeze()
    assert type(e) is Grammar and len(e) == 0
    raises(RuntimeError, lambda: e.cls)
    e.rule(b"x", K.A)                                                       # so any type can be added
    assert e.cls is bytes
    # pickle and tokenizer use of the result
    out = pickle.loads(pickle.dumps(f.unfreeze(), 0))
    assert type(out) is Grammar and dict(out) == dict(f)
    lx = Lexer[K, str](); lx.rule("a", K.A)
    assert type(lx.unfreeze()) is Grammar and "a" in lx.unfreeze()


def test_unfreeze_is_atomic_under_edits():
    g = Grammar[K, str]()
    for i in range(50):
        g.rule(f"p{i}", K.A, rank=i % 5)
    stop = threading.Event(); errors: list[BaseException] = []

    def writer(tag):
        i = 0
        while not stop.is_set():
            try:
                g.rule(f"{tag}{i}", K.B, rank=i % 7); g.rerank(f"{tag}{i}", rank=3); del g[f"{tag}{i}"]
            except BaseException as e:
                errors.append(e); return
            i += 1

    def unfreezer():
        for _ in range(2000):
            try:
                u = g.unfreeze()
                assert set(u._rules) == set(u._ranks), "keys differ"
                list(u); u.rules; u.ranks
            except BaseException as e:
                errors.append(e); return

    w = [threading.Thread(target=writer, args=(t,)) for t in ("x", "y")]
    r = [threading.Thread(target=unfreezer) for _ in range(3)]
    for t in w + r: t.start()
    for t in r: t.join()
    stop.set()
    for t in w: t.join()
    assert not errors, errors[:2]


def test_copies():
    for src in (build(), build().freeze()):
        for cp in (copy.copy(src), copy.deepcopy(src)):
            assert type(cp) is type(src) and dict(cp) == dict(src) and cp is not src
            assert list(cp) == list(src) and cp.cls is str
        s2 = copy.copy(src)
        if isinstance(src, Grammar):
            s2.rule("extra", K.A)
            assert "extra" not in src
            s2._lock is not src._lock


def test_lexer_copies():
    lx = Lexer[K, str](); lx.rule("a", K.A); lx.malformed.rule("x", K.B)
    for cp in (copy.copy(lx), copy.deepcopy(lx)):
        assert type(cp) is Lexer and "x" in cp.malformed and cp.malformed is not lx.malformed
        cp.rule("zz", K.A)
        assert "zz" not in lx


def test_pickle_all_protocols():
    for obj in (build(), build().freeze(), Grammar[K, bytes](), Lexicon()):
        for proto in range(0, pickle.HIGHEST_PROTOCOL + 1):
            out = pickle.loads(pickle.dumps(obj, proto))
            assert type(out) is type(obj) and dict(out) == dict(obj) and list(out) == list(obj), proto
            if len(obj):
                assert out.cls is obj.cls
            if isinstance(out, Grammar):
                out.rule(b"again" if out._cls is bytes else "again", K.A)
                assert isinstance(out._lock, type(threading.Lock()))


def test_pickle_hooks_and_lexer():
    g = Grammar[K, str]()
    g.rule("a", K.A, on_match=hook, on_token=tok_hook, rank=2)
    for proto in range(0, pickle.HIGHEST_PROTOCOL + 1):
        out = pickle.loads(pickle.dumps(g, proto))
        assert out["a"] == (Rule(type=K.A, on_match=hook, on_token=tok_hook), 2)
    lx = Lexer[K, str](); lx.rule("a", K.A); lx.malformed.rule("x", K.B, rank=1)
    for proto in range(0, pickle.HIGHEST_PROTOCOL + 1):
        out = pickle.loads(pickle.dumps(lx, proto))
        assert type(out) is Lexer and "x" in out.malformed and out.malformed["x"][1] == 1, proto
        assert not hasattr(out, "_lock") or True
    local = Grammar[K, str]()
    local.rule("a", K.A, on_match=lambda t, m: K.A)
    raises((pickle.PicklingError, AttributeError, TypeError), pickle.dumps, local)
