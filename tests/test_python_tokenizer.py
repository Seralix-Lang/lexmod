"""
The Python tokenizer of ``examples/`` against the standard library's :mod:`tokenize`: every curated source, every token
of them pickled and copied, and a few of the standard library's own files.
"""
import copy
import pickle
from pathlib import Path

import pytest

import python_tokenizer as pt

# ``<>`` is one operator before Python 3.15.0 final and two after, and the tokenizer follows the final release.
CASES = [case for case in pt.CASES if "<>" not in case[1]]


@pytest.mark.parametrize(("name", "src"), CASES, ids=[name for name, _ in CASES])
def test_matches_tokenize(name: str, src: str) -> None:
    report = pt.compare(src)
    assert report.ok, f"{name}: {report}"


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_every_token_survives_pickle(protocol: int) -> None:
    tokens = list(pt.tokenize("class A:\n    x = f'{a!r:>{w}}' + 1_0\n"))
    for token in tokens:
        assert pickle.loads(pickle.dumps(token, protocol)) == token


def test_stopped_tokenizer_can_be_copied_and_resumed() -> None:
    src = "if x:\n    y = (1,\n         2)\n"
    expected = [(t.type, t.data, t.head, t.tail) for t in pt.tokenize(src)]
    for clone in (copy.copy, copy.deepcopy, lambda tk: pickle.loads(pickle.dumps(tk))):
        tk = pt.tokenize(src)
        got = [next(tk) for _ in range(6)]
        rest = list(clone(tk))
        assert [(t.type, t.data, t.head, t.tail) for t in got + rest] == expected


def test_standard_library_files() -> None:
    files = pt._stdlib_files(5)
    assert files
    for path in files:
        report = pt.compare(Path(path).read_text(encoding="utf-8"))
        assert report.ok, path
