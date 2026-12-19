"""
Building a grammar: rules, ranks, setting, dropping and the decorators.
"""
import warnings

import regex

from helpers import K, build, hook, raises, tok_hook
from lexmod.rules.lexicogrammar import Grammar, Lexicon, Rule, Skip
from lexmod.rx import Regex


def test_order_and_match():
    g = build()
    assert [r.re for r in g] == ["b+", "[ab]+", "a", r"\s+"]
    assert list(g.ranks.values()) == [2, 1, 0, 0]
    got = [(r.re, m.group()) for r, m in g.match("bba")]
    assert got == [("b+", "bb"), ("[ab]+", "bba")], got
    got = [(r.re, m.group()) for r, m in g.match("abb", 1)]
    assert got == [("b+", "bb"), ("[ab]+", "bb")], got
    assert [(r.re, m.group()) for r, m in g.match("xab", 1, 2)] == [("[ab]+", "a"), ("a", "a")]


def test_tie_length_then_insertion():
    g = Grammar[K, str]()
    g.rule(r"ab", K.A); g.rule(r"a", K.B); g.rule(r"a.", K.C)
    got = [r.re for r, _ in g.match("ab")]
    assert got == ["ab", "a.", "a"], got


def test_cls_lifecycle():
    g = Grammar[K, str]()
    raises(RuntimeError, lambda: g.cls)
    g.rule("a", K.A)
    assert g.cls is str
    del g["a"]
    raises(RuntimeError, lambda: g.cls)
    g.rule(b"a", K.A)
    assert g.cls is bytes


def test_type_errors():
    g = build()
    raises(TypeError, g.rule, b"x", K.A, contains="expected a str pattern, got a bytes pattern")
    raises(KeyError, lambda: g[b"x"])                     # a lookup only fails with KeyError
    raises(KeyError, lambda: g[5])
    raises(KeyError, g.__delitem__, b"x")
    raises(KeyError, g.__delitem__, 5)
    assert b"x" not in g and 5 not in g and "a" in g       # so `in` answers False, no override needed
    assert g.get(b"x") is None and g.get(5, "d") == "d" and g.pop(b"x", None) is None
    assert "__contains__" not in vars(Grammar) and "__contains__" not in vars(Lexicon)
    f = g.freeze()
    raises(KeyError, lambda: f[b"x"]); assert b"x" not in f and 5 not in f
    assert b"x" not in Grammar() and 5 not in Grammar()
    raises(ValueError, g.drop, b"x", contains="no rule to drop")
    raises(TypeError, g.drop, 5)
    raises(TypeError, g.rule, 5, K.A)
    assert len(g) == 4                                      # nothing was touched
    raises(TypeError, g.__setitem__, "z", 5, contains="got int")
    raises(TypeError, g.__setitem__, "z", (K.A, True))
    raises(TypeError, lambda: g.rerank("a", rank=True))
    raises(TypeError, lambda: g.rerank("a", rank=1.5))


def test_safe_contains():
    g = build()
    assert "a" in g and r"b+" in g and Regex("a") in g and ("a", 0) in g
    assert ("a", regex.I) not in g and "zz" not in g
    assert b"a" not in g and 5 not in g and None not in g and 1.5 not in g and [] not in g
    assert "a" not in Grammar[K, str]() and b"a" not in Grammar[K, str]()
    f = g.freeze()
    assert "a" in f and b"a" not in f and 5 not in f
    by = Grammar[K, bytes](); by.rule(b"a", K.A)
    assert b"a" in by and "a" not in by
    assert Lexicon().__contains__("a") is False
    raises(regex.error, lambda: "(" in g)          # an invalid pattern is an error, not a missing key
    raises(KeyError, lambda: g[b"a"])              # indexing with a wrong type fails with KeyError only
    d = dict(g); assert Regex("a") in d


def test_mapping_api():
    g = build()
    assert len(g) == 4 and "a" in g and r"zz" not in g
    assert g["a"] == (Rule(type=K.A), 0)
    raises(KeyError, lambda: g["zz"])
    assert g.get("zz") is None
    assert list(g.keys()) == list(g)
    assert dict(g.items())[Regex("a")][1] == 0


def test_skip_rules():
    g = build()
    assert g[r"\s+"] == (Rule(), 0)
    raises(ValueError, g.rule, r"\s+", K.A, contains="already a skip rule")
    raises(ValueError, g.skip, r"\s+", contains="skip rule")
    g.skip("a")  # skip over a normal rule is allowed
    assert g["a"][0] == Rule()


def test_rank_rules():
    g = build()
    raises(ValueError, g.rule, "a", K.B, rank=3, contains="rerank()")
    raises(ValueError, g.rule, "a", K.B, rank=0, contains="rerank()")
    g.rule("a", on_match=hook)   # no rank given: keeps the rank and adds the field
    assert g["a"] == (Rule(type=K.A, on_match=hook), 0)
    g.rerank("a", rank=5)
    assert next(iter(g)).re == "a" and g["a"][1] == 5
    assert [r.re for r in g][0] == "a"
    raises(ValueError, lambda: g.rerank("nope", rank=1), contains="no rule to rerank")
    g.skip("new", rank=4)
    assert g["new"][1] == 4


def test_rerank_forms():
    g = Grammar[K, str]()
    g.rule(r"a", K.A); g.rule((r"b", regex.I), K.B); g.rule(r"c", K.C)
    g.rerank(r"a", rank=3)
    g.rerank(r"b", regex.I, rank=2)
    g.rerank(Regex(r"c"), rank=1)
    g.rerank((r"c"), 0, rank=1)
    assert [(r.re, n) for r, n in g.ranks.items()] == [("a", 3), ("b", 2), ("c", 1)]
    assert next(iter(g)).re == "a"
    raises(TypeError, lambda: g.rerank(Regex(r"a"), regex.I, rank=1), contains="flags cannot be given")
    raises(TypeError, lambda: g.rerank(b"a", rank=1), contains="str pattern")
    raises(ValueError, lambda: g.rerank(r"b", rank=1), contains="no rule to rerank")      # flags differ
    raises(ValueError, lambda: g.rerank(r"a", rank=-1), contains="not negative")
    raises(TypeError, lambda: g.rerank(r"a", rank="1"), contains="int rank")
    raises(TypeError, lambda: g.rerank(r"a", rank=True), contains="int rank")
    raises(TypeError, lambda: g.rerank(r"a", 1))                                         # rank is keyword only
    assert g[r"a"][1] == 3


def test_merge_fills_only_missing_fields():
    g = Grammar[K, str]()
    g.rule("x", K.A)
    g["x"] = {"on_match": hook}
    assert g["x"] == (Rule(type=K.A, on_match=hook), 0)
    g["x"] = Rule(on_token=tok_hook)
    assert g["x"] == (Rule(type=K.A, on_match=hook, on_token=tok_hook), 0)
    raises(ValueError, g.__setitem__, "x", K.B, contains="already has type")
    raises(ValueError, g.__setitem__, "x", {"on_match": tok_hook, "on_token": hook}, contains="on_match and on_token")
    assert g["x"] == (Rule(type=K.A, on_match=hook, on_token=tok_hook), 0)        # a failure changes nothing
    g["x"] = Rule()                                                                # empty rule is a skip: replaces
    assert g["x"] == (Rule(), 0)
    # only on_match first, type later
    g["y"] = {"on_match": hook}
    g["y"] = K.B
    assert g["y"] == (Rule(type=K.B, on_match=hook), 0)
    raises(ValueError, g.__setitem__, "y", K.C)                                    # equal or not, a set field stays
    raises(ValueError, g.__setitem__, "y", K.B)


def test_skip_rule_rejects_any_reset():
    g = Grammar[K, str]()
    g.skip("s", rank=2)
    for value in (Skip, (Skip, 1), K.A, {"type": K.A}, Rule(type=K.A), Rule(), {}, (K.A, 3)):
        raises(ValueError, g.__setitem__, "s", value, contains="already a skip rule")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raises(ValueError, g.__setitem__, "s", None, contains="already a skip rule")
    assert g["s"] == (Rule(), 2)
    g.rule("n", K.A)
    g["n"] = Skip                                                                  # a skip replaces a normal rule
    assert g["n"] == (Rule(), 0)
    raises(ValueError, g.__setitem__, "n", K.A)


def test_none_is_a_discouraged_skip():
    import warnings
    g = Grammar[K, str]()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g["a"] = None
        g["b"] = (None, 4)
    assert [x.category for x in w] == [UserWarning, UserWarning], w
    assert all("use Skip" in str(x.message) for x in w)
    assert w[0].filename == __file__ and w[1].filename == __file__      # points at the caller
    assert g["a"] == (Rule(), 0) and g["b"] == (Rule(), 4)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g["c"] = Skip; g.skip("d"); g.rule("e", K.A)
    assert not w
    # with warnings as errors nothing is changed
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raises(UserWarning, g.__setitem__, "z", None)
        raises(UserWarning, g.__setitem__, "z", (None, 1))
    assert "z" not in g
    raises(TypeError, g.__setitem__, "z", (None, True))
    raises(TypeError, g.__setitem__, "z", (None, "1"))
    h = Grammar[K, str](); h.rule("q", K.A)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raises(ValueError, h.__setitem__, "q", (None, 3), contains="rerank()") # rank on an existing one still raises
        h["q"] = None                                                         # a skip replaces a normal rule
    assert h["q"] == (Rule(), 0)


def test_on_token_needs_a_current_rule():
    g = Grammar[K, str]()
    raises(ValueError, g.__setitem__, "t", {"on_token": tok_hook}, contains="on_token alone")
    raises(ValueError, g.__setitem__, "t", Rule(on_token=tok_hook))
    raises(ValueError, g.on_token("t"), tok_hook)
    raises(ValueError, g.__setitem__, "t", (Rule(on_token=tok_hook), 5))
    assert len(g) == 0
    raises(RuntimeError, lambda: g.cls)                                            # nothing was pinned either
    g["t"] = {"on_token": tok_hook, "type": K.A}                                   # with a type: fine
    g["u"] = {"on_token": tok_hook, "on_match": hook}                              # with an on_match: fine
    g.on_token("v", K.B)(tok_hook)                                                 # the decorator can give the type
    assert g["v"] == (Rule(type=K.B, on_token=tok_hook), 0)
    g.rule("w", K.C)
    g.on_token("w")(tok_hook)                                                      # a current rule: fine
    assert g["w"] == (Rule(type=K.C, on_token=tok_hook), 0)
    g.on_match("m")(hook)                                                          # an on_match alone is fine
    g.on_token("m")(tok_hook)
    assert g["m"] == (Rule(on_match=hook, on_token=tok_hook), 0)


def test_rank_and_atomicity():
    g = Grammar[K, str]()
    raises(ValueError, g.__setitem__, "t", ({"on_token": tok_hook}, 3))
    assert len(g) == 0
    g["r"] = (K.A, 3)
    raises(ValueError, g.__setitem__, "r", ({"on_match": hook}, 3), contains="use rerank()")
    raises(ValueError, g.__setitem__, "r", ({"on_match": hook}, 0), contains="use rerank()")
    assert g["r"] == (Rule(type=K.A), 3)
    g["r"] = {"on_match": hook}
    assert g["r"] == (Rule(type=K.A, on_match=hook), 3)        # the rank stays


def test_pin_order_cache_invalidation():
    g = build()
    list(g)
    g.rerank("a", rank=9)
    assert [r.re for r in g][0] == "a"
    g.rule("c", K.C, rank=10)
    assert [r.re for r in g][0] == "c"
    del g["c"]
    assert [r.re for r in g][0] == "a"


def test_delete_clears_rank():
    g = build()
    del g["b+"]
    assert len(g) == 3 and len(g.ranks) == 3 and "b+" not in g
    assert Regex("b+") not in g._ranks and Regex("b+") not in g._rules
    assert list(g.rules) == list(g)
    g.rule("b+", K.B)   # re-adding after delete behaves like a new pattern
    assert g["b+"][1] == 0
    raises(KeyError, g.__delitem__, "b+x")


def test_drop_method():
    g = build()
    g.drop("a")
    assert "a" not in g
    raises(ValueError, g.drop, "a", contains="no rule to drop")
    g.rule((r"x", regex.I), K.A)
    g.drop(r"x", regex.I)
    assert (r"x", regex.I) not in g


def test_decorators():
    g = Grammar[K, str]()

    @g.on_match(r"\d+", rank=3)
    @g.on_match(r"0x\d+")
    def num(t, m):
        return K.A

    @g.on_token(r"[a-z]+", K.B)
    def name(t, tok):
        return None

    @g.on_match(r"[A-Z]+", K.C)
    def upper(t, m):
        return None

    assert g[r"\d+"] == (Rule(on_match=num), 3)
    assert g[r"[A-Z]+"] == (Rule(type=K.C, on_match=upper), 0)
    assert g[r"0x\d+"][1] == 0
    assert g[r"[a-z]+"] == (Rule(type=K.B, on_token=name), 0)
