"""
What the tests share. The hooks are module level functions because a hook has to be importable to be pickled.
"""
from enum import Enum, auto

from lexmod.rules.lexicogrammar import Grammar


class K(Enum):
    A = auto()
    B = auto()
    C = auto()


def hook(tokenizer, match):
    return K.C


def tok_hook(tokenizer, token):
    return None


def raises(exc, fn, *args, contains=None, **kw):
    """
    Call ``fn`` and check that it raises ``exc``, with ``contains`` in its message.
    """
    try:
        fn(*args, **kw)
    except exc as e:
        if contains is not None:
            assert contains in str(e), (contains, str(e))
        return
    raise AssertionError(f"{exc.__name__} not raised")


def build() -> Grammar:
    g = Grammar[K, str]()
    g.rule(r"a", K.A)
    g.rule(r"b+", K.B, rank=2)
    g.rule(r"[ab]+", K.C, rank=1)
    g.skip(r"\s+")
    return g
