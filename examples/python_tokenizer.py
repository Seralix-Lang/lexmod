"""
Python tokenizer
~~~~~~~~~~~~~~~~

A tokenizer for Python 3.15 source built on lexmod, and a harness that checks it against the standard
library's :mod:`tokenize`, token by token, and reports with rich.

The tokenizer is a stack of scopes and nothing else. The scope on top decides what matches:

* ``bol(ws)``    start of a logical line, reads the indentation and decides INDENT, DEDENT or neither
* ``body(ws)``   the rest of a logical line, where a newline ends the line
* ``eof(ws)``    the end of the source, where the DEDENTs and the ENDMARKER come from
* ``group()``    inside brackets, where a newline is only NL
* ``fstr(key)``  the text of an f-string or t-string
* ``fexpr(key)`` a replacement field ``{...}`` of one
* ``fspec(key)`` the format spec of a replacement field

``ws`` is the stack of indentation widths, so the indentation lives in which lexicon is on top and the tokenizer needs
no state of its own. It can be pickled and copied at any token.

Both read the sanitized source of the tokenizer, where tabs are four spaces and carriage returns are gone, so the
positions can be compared. The only difference known is an unmatched ``)`` or ``]`` inside the replacement field of an
f-string that never closes: tokenize gives up the f-string there and ends without an error, the tokenizer fails.

Run ``main()`` for the report, or ``main(src)`` to compare one source.
"""
import dataclasses
import functools
import copy
import io
import pickle
import random
import sysconfig
import time
import tokenize as std
import warnings
from enum import Enum, auto
from functools import partial
from pathlib import Path
from typing import NamedTuple

lazy from collections.abc import Callable, Sequence

lazy from regex import Match

lazy from rich.console import Console, Group
lazy from rich.panel import Panel
lazy from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
lazy from rich.rule import Rule as Divider
lazy from rich.syntax import Syntax
lazy from rich.table import Table
lazy from rich.text import Text

lazy from lexmod.rules.lexicogrammar import Grammar, Lexicon, Skip
lazy from lexmod.stream.cursor import Cursor
lazy from lexmod.stream.token import Token
lazy from lexmod.stream.tokenizer import Tokenizer


class PyTok(Enum):
    """
    The token types, named as in :mod:`tokenize`.
    """
    ENDMARKER = auto()
    NAME = auto()
    NUMBER = auto()
    STRING = auto()
    NEWLINE = auto()
    INDENT = auto()
    DEDENT = auto()
    OP = auto()
    COMMENT = auto()
    NL = auto()
    FSTRING_START = auto()
    FSTRING_MIDDLE = auto()
    FSTRING_END = auto()
    TSTRING_START = auto()
    TSTRING_MIDDLE = auto()
    TSTRING_END = auto()


type Tk = Tokenizer[PyTok, str]
type Tok = Token[PyTok, str]
type Indents = tuple[int, ...]
type Gram = Grammar[PyTok, str]


class FKey(NamedTuple):
    """
    What tells one f-string or t-string from another for the scopes that read it.

    :ivar t: ``True`` for a t-string
    :ivar q: The quote character
    :ivar triple: Whether the quote is tripled
    :ivar raw: Whether the string is raw
    """
    t: bool
    q: str
    triple: bool
    raw: bool


# ---------------------------------------------------------------------------------------------------- patterns

NAME = r"(?:[A-Za-z_]|[^\x00-\x7f])(?:[A-Za-z0-9_]|[^\x00-\x7f])*"

_DEC = r"[0-9](?:_?[0-9])*"
_EXP = rf"[eE][+-]?{_DEC}"
_FLOAT = rf"(?:{_DEC}\.(?:{_DEC})?(?:{_EXP})?|\.{_DEC}(?:{_EXP})?|{_DEC}{_EXP})"
NUMBER = (
    rf"(?:{_FLOAT}|{_DEC})[jJ]"
    rf"|{_FLOAT}"
    r"|0[xX](?:_?[0-9a-fA-F])+"
    r"|0[bB](?:_?[01])+"
    r"|0[oO](?:_?[0-7])+"
    rf"|{_DEC}"
)

# a number that can only be an error, with what is wrong with it
BAD_NUMBERS: tuple[tuple[str, str], ...] = (
    ("invalid hexadecimal literal", r"0[xX](?!_?[0-9a-fA-F])"),
    ("invalid binary literal", r"0[bB](?!_?[01])"),
    ("invalid octal literal", r"0[oO](?!_?[0-7])"),
    ("invalid digit in binary literal", r"0[bB](?:_?[01])*_?[2-9]"),
    ("invalid digit in octal literal", r"0[oO](?:_?[0-7])*_?[89]"),
    ("invalid hexadecimal literal", r"0[xX](?:_?[0-9a-fA-F])+_(?![0-9a-fA-F])"),
    ("invalid decimal literal", rf"(?:{_FLOAT}|{_DEC}|0[bB](?:_?[01])+|0[oO](?:_?[0-7])+)(?<=[0-9])_(?![0-9])"),
    ("invalid decimal literal", rf"(?:{_DEC}|{_DEC}\.(?:{_DEC})?|\.{_DEC})[eE][+-](?![0-9])"),
)

STRING = (
    r"""(?i:[rbu]|br|rb)?(?:"""
    r"""'''(?:[^\\']|\\(?s:.)|'(?!''))*'''"""
    r'''|"""(?:[^\\"]|\\(?s:.)|"(?!""))*"""'''
    r"""|'(?:[^'\\\n]|\\(?s:.))*'"""
    r'''|"(?:[^"\\\n]|\\(?s:.))*")'''
)

OPENER = r"""(?i:[rbu]|br|rb)?(?:'''|\"\"\")"""  # a triple quote that nothing closes, which longer strings outmatch

FSTART = r"""(?P<prefix>(?i:fr|rf|f|tr|rt|t))(?P<quote>'''|\"\"\"|'|")"""

OP = r"\.\.\.|\*\*=?|//=?|>>=?|<<=?|->|[-+*/%&|^@<>=!:]=|[-+*/%&|^@<>=!~.,;:$?`]"
OPEN = r"[(\[{]"
CLOSE = r"[)\]}]"


# ---------------------------------------------------------------------------------------------------- helpers

def _swap(tk: Tk, lexicon: Lexicon[PyTok, str]) -> None:
    """
    Replace the scope on top by another, for the scopes that follow one another instead of nesting.
    """
    tk.leave()
    tk.enter(lexicon)


def _eof(tk: Tk) -> Cursor:
    """
    Where tokenize puts the DEDENTs and the ENDMARKER: the start of the line after the last, which is where the source
    ends only if it ends with a newline.
    """
    if tk.src and not tk.src.endswith("\n"):
        return Cursor(tk.cursor.row + 1, 1)
    return tk.cursor


def _implied(tk: Tk, type: PyTok, match: Match[str]) -> Tok:
    """
    The NEWLINE or NL of a last line that has no newline: tokenize makes it up, with no text but one column of width.
    """
    head: Cursor = tk.cursor
    return Token(type, "", match.span(), head, Cursor(head.row, head.col + 1))


def _fail(tk: Tk, message: str, error: type[SyntaxError] = SyntaxError) -> SyntaxError:
    """
    A syntax error that says where the tokenizer is.
    """
    return error(f"{message} (line {tk.cursor.row}, column {tk.cursor.col})")


# ---------------------------------------------------------------------------------------------------- hooks

def open_group(tk: Tk, match: Match[str]) -> None:
    tk.enter(group())


def close_group(tk: Tk, match: Match[str]) -> None:
    tk.leave()


def unexpected_eof(tk: Tk, match: Match[str]) -> None:
    raise _fail(tk, "unexpected EOF in multi-line statement")


def unterminated(tk: Tk, match: Match[str]) -> None:
    raise _fail(tk, "EOF in multi-line string")


def bad_number(message: str, tk: Tk, match: Match[str]) -> None:
    raise _fail(tk, f"{message} {match.group()!r}")


def line_end(type: PyTok, tk: Tk, match: Match[str]) -> Tok:
    # tokenize ends the token of a newline on its own line, one column after it starts
    token: Tok = tk.mint(match, type)
    return token._replace(tail=Cursor(token.head.row, token.head.col + 1))


def newline(ws: Indents, tk: Tk, match: Match[str]) -> Tok:
    _swap(tk, bol(ws))
    return line_end(PyTok.NEWLINE, tk, match)


def newline_eof(ws: Indents, tk: Tk, match: Match[str]) -> Tok:
    _swap(tk, eof(ws))
    return _implied(tk, PyTok.NEWLINE, match)


def blank_eof(ws: Indents, tk: Tk, match: Match[str]) -> Tok:
    _swap(tk, eof(ws))
    return _implied(tk, PyTok.NL, match)


def end(ws: Indents, tk: Tk, match: Match[str]) -> Tok:
    head: Cursor = _eof(tk)
    if len(ws) > 1:
        _swap(tk, eof(ws[:-1]))
        return Token(PyTok.DEDENT, "", match.span(), head, head)
    return Token(PyTok.ENDMARKER, "", match.span(), head, head)


def join(ws: Indents, carry: int | None, tk: Tk, match: Match[str]) -> object:
    # a backslash before the first token of a line joins the next line to it, and the first indentation before a
    # backslash that is not at the start of its line is the indentation of the joined line
    _swap(tk, bol(ws, carry or match.end() - match.start() - 2))
    return Skip


def joined_newline(ws: Indents, tk: Tk, match: Match[str]) -> Tok:
    _swap(tk, bol(ws))
    return line_end(PyTok.NL, tk, match)


def indent(ws: Indents, carry: int | None, tk: Tk, match: Match[str]) -> None:
    _swap(tk, body((*ws, carry or match.end() - match.start())))


def same(ws: Indents, tk: Tk, match: Match[str]) -> object:
    _swap(tk, body(ws))
    return Skip


def dedent(ws: Indents, carry: int | None, tk: Tk, match: Match[str]) -> Tok:
    # the DEDENT stands after the indentation, but the indentation is left to the level below to read
    n: int = len(match.group("ws"))
    head: Cursor = Cursor(tk.cursor.row, tk.cursor.col + n)
    _swap(tk, bol(ws[:-1], carry))
    return Token(PyTok.DEDENT, "", (match.start() + n,) * 2, head, head)


def bad_dedent(tk: Tk, match: Match[str]) -> None:
    raise _fail(tk, "unindent does not match any outer indentation level", IndentationError)


def open_fstring(tk: Tk, match: Match[str]) -> PyTok:
    prefix: str = match["prefix"].lower()
    quote: str = match["quote"]
    key: FKey = FKey("t" in prefix, quote[0], len(quote) == 3, "r" in prefix)
    tk.enter(fstr(key))
    return PyTok.TSTRING_START if key.t else PyTok.FSTRING_START


def close_fstring(tk: Tk, match: Match[str]) -> None:
    tk.leave()


def halve(type: PyTok, tk: Tk, match: Match[str]) -> Tok:
    # a doubled brace is one brace of text, and tokenize reports the token as ending after the first of the two
    token: Tok = tk.mint(match, type)
    return token._replace(
        data=token.data[:-1],
        span=(token.span[0], token.span[1] - 1),
        tail=Cursor(token.tail.row, token.tail.col - 1),
    )


def open_field(key: FKey, nested: bool, tk: Tk, match: Match[str]) -> None:
    tk.enter(fexpr(key, nested))


def open_spec(key: FKey, tk: Tk, match: Match[str]) -> None:
    tk.enter(fspec(key, True))


def close_field(key: FKey, nested: bool, tk: Tk, match: Match[str]) -> None:
    tk.leave()
    if nested:  # the field was in a format spec, which goes on after it
        _swap(tk, fspec(key, True))


def spec_text(key: FKey, tk: Tk, match: Match[str]) -> None:
    _swap(tk, fspec(key, False))


def close_spec(tk: Tk, match: Match[str]) -> None:
    tk.leave()  # the spec
    tk.leave()  # its field


# ---------------------------------------------------------------------------------------------------- scopes

def _lexical(g: Gram) -> None:
    """
    The rules of every scope that reads code.
    """
    g.skip(r"[ ]+")
    g.skip(r"\\\n")
    g.rule(r"#[^\n]*", PyTok.COMMENT)
    g.rule(NAME, PyTok.NAME)
    g.rule(NUMBER, PyTok.NUMBER)
    for message, pattern in BAD_NUMBERS:
        g.rule(pattern, on_match=partial(bad_number, message), rank=1)
    g.rule(STRING, PyTok.STRING)
    g.rule(OPENER, on_match=unterminated)
    g.rule(FSTART, on_match=open_fstring)
    g.rule(OPEN, PyTok.OP, on_match=open_group)
    g.rule(OP, PyTok.OP)


@functools.cache
def body(ws: Indents) -> Lexicon[PyTok, str]:
    """
    The rest of a logical line, at the indentation ``ws``.
    """
    g: Gram = Grammar()
    _lexical(g)
    g.rule(CLOSE, PyTok.OP)
    g.rule(r"\n", on_match=partial(newline, ws))
    g.rule(r"(?<!\\\n)\Z", PyTok.NEWLINE, on_match=partial(newline_eof, ws))
    g.rule(r"(?<=\\\n)\Z", on_match=unexpected_eof)
    return g.freeze()


@functools.cache
def bol(ws: Indents, carry: int | None = None) -> Lexicon[PyTok, str]:
    """
    The start of a logical line, at the indentation ``ws``: blank and comment lines stay here, and any other line
    leaves for the scope of its own indentation.

    :param ws: The indentation widths
    :param carry: ``None`` at the start of a line. After a backslash that joins the next line, the width of the
        indentation before it, which decides the indentation of the joined line, or ``0`` if there was none
    """
    width: int = ws[-1]
    g: Gram = Grammar()
    g.skip(r"[ ]+(?=\n|#|\Z)")
    g.rule(r"[ ]*\\\n", on_match=partial(join, ws, carry))
    g.rule(r"#[^\n]*", PyTok.COMMENT)
    g.rule(r"(?<=[^\n])\Z", PyTok.NL, on_match=partial(blank_eof, ws))
    if carry is None:
        g.rule(r"\n", on_match=partial(line_end, PyTok.NL))
        g.rule(r"(?<![^\n])\Z", on_match=partial(end, ws))
    else:
        g.rule(r"\n", on_match=partial(joined_newline, ws))
        g.rule(r"(?<![^\n])\Z", on_match=unexpected_eof)

    if carry:  # the indentation is the one before the backslash, and the spaces after it only place the token
        if carry > width:
            g.rule(r"[ ]*(?=[^ \n#])", PyTok.INDENT, on_match=partial(indent, ws, carry))
        elif carry == width:
            g.rule(r"[ ]*(?=[^ \n#])", on_match=partial(same, ws))
        elif len(ws) > 1 and carry <= ws[-2]:
            g.rule(r"(?=(?P<ws>[ ]*)[^ \n#])", on_match=partial(dedent, ws, carry))
        else:
            g.rule(r"(?=[ ]*[^ \n#])", on_match=bad_dedent)
        return g.freeze()

    g.rule(rf"[ ]{{{width + 1},}}(?=[^ \n#])", PyTok.INDENT, on_match=partial(indent, ws, carry))
    g.rule(rf"[ ]{{{width}}}(?=[^ \n#])" if width else r"(?=[^ \n#])", on_match=partial(same, ws))
    if len(ws) > 1:
        parent: int = ws[-2]
        g.rule(rf"(?=(?P<ws>[ ]{{0,{parent}}})[^ \n#])", on_match=partial(dedent, ws, carry))
        if parent + 1 < width:
            g.rule(rf"(?=[ ]{{{parent + 1},{width - 1}}}[^ \n#])", on_match=bad_dedent)
    return g.freeze()


@functools.cache
def eof(ws: Indents) -> Lexicon[PyTok, str]:
    """
    The end of the source, where each indentation level gives a DEDENT and then comes the ENDMARKER.
    """
    g: Gram = Grammar()
    g.rule(r"\Z", on_match=partial(end, ws))
    return g.freeze()


@functools.cache
def group() -> Lexicon[PyTok, str]:
    """
    Inside brackets, where a newline is not the end of the line.
    """
    g: Gram = Grammar()
    _lexical(g)
    g.rule(r"\n", on_match=partial(line_end, PyTok.NL))
    g.rule(CLOSE, PyTok.OP, on_match=close_group)
    g.rule(r"\Z", on_match=unexpected_eof)
    return g.freeze()


def _units(key: FKey) -> str:
    """
    One piece of the text of an f-string: any character but a brace or the quote, and the escapes.
    """
    q: str = key.q
    units: list[str] = []
    units.append(r"\\(?=[{}])")
    units.append(r"\\(?s:.)")
    if key.triple:
        units.append(rf"{q}(?!{q}{q})")
        units.append(rf"[^{{}}\\{q}]")
    else:
        units.append(rf"[^{{}}\\{q}\n]")
    return "|".join(units)


def _middles(key: FKey) -> list[str]:
    """
    The patterns of a piece of text. A named escape such as ``\\N{DIGIT ONE}`` ends the piece it is in.
    """
    units: str = _units(key)
    middles: list[str] = [rf"(?:{units})+"]
    if not key.raw:
        middles.insert(0, rf"(?:{units})*\\N\{{[^}}\n]*\}}")
    return middles


@functools.cache
def fstr(key: FKey) -> Lexicon[PyTok, str]:
    """
    The text of an f-string or t-string, up to its closing quote.
    """
    middle: PyTok = PyTok.TSTRING_MIDDLE if key.t else PyTok.FSTRING_MIDDLE
    last: PyTok = PyTok.TSTRING_END if key.t else PyTok.FSTRING_END
    units: str = _units(key)
    g: Gram = Grammar()
    g.rule(rf"(?:{units})*(?:\{{\{{|\}}\}})", middle, on_match=partial(halve, middle))
    for pattern in _middles(key):
        g.rule(pattern, middle)
    g.rule(r"\{", PyTok.OP, on_match=partial(open_field, key, False))
    g.rule(key.q * 3 if key.triple else key.q, last, on_match=close_fstring)
    g.rule(r"\Z", on_match=unexpected_eof)
    return g.freeze()


@functools.cache
def fexpr(key: FKey, nested: bool) -> Lexicon[PyTok, str]:
    """
    A replacement field of an f-string, where a colon starts the format spec and a closing brace ends the field.
    """
    g: Gram = Grammar()
    _lexical(g)
    g.rule(r"\n", on_match=partial(line_end, PyTok.NL))
    g.rule(r":", PyTok.OP, on_match=partial(open_spec, key), rank=1)
    g.rule(r"\}", PyTok.OP, on_match=partial(close_field, key, nested))
    g.rule(r"\Z", on_match=unexpected_eof)
    return g.freeze()


@functools.cache
def fspec(key: FKey, fresh: bool) -> Lexicon[PyTok, str]:
    """
    The format spec of a replacement field. It is ``fresh`` before its first text and after a field inside it, where
    tokenize gives an empty piece of text if the closing brace follows.
    """
    middle: PyTok = PyTok.TSTRING_MIDDLE if key.t else PyTok.FSTRING_MIDDLE
    g: Gram = Grammar()
    if fresh:
        g.rule(r"(?=\})", middle, rank=1)
    for pattern in _middles(key):
        g.rule(pattern, middle, on_match=partial(spec_text, key) if fresh else None)
    g.rule(r"\{", PyTok.OP, on_match=partial(open_field, key, True))
    g.rule(r"\}", PyTok.OP, on_match=close_spec)
    g.rule(r"\Z", on_match=unexpected_eof)
    return g.freeze()


def tokenize(src: str, /) -> Tk:
    """
    Tokenize Python source like :func:`tokenize.generate_tokens` does, on the sanitized source of the tokenizer.

    :param src: The source
    :return: The tokenizer, an iterator of tokens
    :raises SyntaxError: If the source has a null character, and when the tokens are read, if it cannot be tokenized
    """
    if "\x00" in src:
        raise SyntaxError("source code cannot contain null bytes")
    tk: Tk = Tokenizer(src, Grammar().freeze())
    tk.enter(bol((0,)))
    return tk


# ---------------------------------------------------------------------------------------------------- comparison

class Row(NamedTuple):
    """
    A token as :mod:`tokenize` shows it: the name of the type, the text and the positions, with columns from 0.
    """
    type: str
    string: str
    start: tuple[int, int]
    end: tuple[int, int]


@dataclasses.dataclass(slots=True)
class Report:
    """
    What the tokenizer and :mod:`tokenize` made of one source.

    :ivar src: The sanitized source both read
    :ivar mine: The tokens of the tokenizer
    :ivar theirs: The tokens of tokenize
    :ivar mine_error: What stopped the tokenizer, or ``None``
    :ivar their_error: What stopped tokenize, or ``None``
    :ivar first: The index of the first token where they differ, or ``None``
    :ivar seconds: The time the tokenizer and tokenize took
    """
    src: str
    mine: list[Row]
    theirs: list[Row]
    mine_error: Exception | None
    their_error: Exception | None
    first: int | None
    seconds: tuple[float, float]

    @property
    def status(self) -> str:
        """
        ``match`` for the same tokens, ``both fail`` for the same tokens up to an error in both, and for anything else
        what went wrong: ``mismatch``, ``missed error``, ``false error`` or ``crash``.
        """
        if self.mine_error is not None and not isinstance(self.mine_error, SyntaxError):
            return "crash"
        if self.first is not None:
            return "mismatch"
        if self.mine_error is None and self.their_error is None:
            return "match" if len(self.mine) == len(self.theirs) else "mismatch"
        if self.mine_error is not None and self.their_error is not None:
            return "both fail"
        return "missed error" if self.their_error is not None else "false error"

    @property
    def ok(self) -> bool:
        return self.status in ("match", "both fail")


def _reference(src: str) -> tuple[list[Row], Exception | None]:
    rows: list[Row] = []
    error: Exception | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            for token in std.generate_tokens(io.StringIO(src).readline):
                rows.append(Row(std.tok_name[token.type], token.string, token.start, token.end))
        except (std.TokenError, SyntaxError) as err:
            error = err
    return rows, error


def _candidate(tk: Tk) -> tuple[list[Row], Exception | None]:
    rows: list[Row] = []
    error: Exception | None = None
    try:
        for token in tk:
            rows.append(Row(
                token.type.name,
                token.data,
                (token.head.row, token.head.col - 1),
                (token.tail.row, token.tail.col - 1),
            ))
    except Exception as err:  # a crash is a result too
        error = err
    return rows, error


def compare(src: str, /) -> Report:
    """
    Tokenize a source with both and compare the tokens.
    """
    try:
        tk: Tk = tokenize(src)
    except SyntaxError as err:  # nothing to read, tokenize fails on it as well
        theirs, their_error = _reference(src)
        return Report(src, [], theirs, err, their_error, None, (0.0, 0.0))
    sanitized: str = tk.src

    started: float = time.perf_counter()
    mine, mine_error = _candidate(tk)
    middle: float = time.perf_counter()
    theirs, their_error = _reference(sanitized)
    finished: float = time.perf_counter()

    first: int | None = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), None)
    return Report(sanitized, mine, theirs, mine_error, their_error, first, (middle - started, finished - middle))


# ---------------------------------------------------------------------------------------------------- report

console: Console = Console(highlight=False)

STDLIB_FILES: int = 40  # files of the standard library to compare, -1 for all of them
FUZZ_SOURCES: int = 500  # random sources to compare
FUZZ_SEED: int = 0

STATUS_STYLE: dict[str, str] = {
    "match": "green",
    "both fail": "yellow",
    "mismatch": "bold red",
    "missed error": "bold red",
    "false error": "bold red",
    "crash": "bold white on red",
}


def _cell(row: Row | None, other: Row | None) -> Text:
    if row is None:
        return Text("—", style="dim")
    good: bool = row == other
    (a, b), (c, d) = row.start, row.end
    return Text.assemble(
        (f"{row.type:<14}", "dim" if good else "bold red"),
        (f" {a}:{b}-{c}:{d:<5}", "dim" if good else "red"),
        (f" {row.string!r}", "default" if good else "bold red"),
    )


def explain(report: Report, /, *, context: int = 6, title: str | None = None) -> None:
    """
    Show a report: the source, then the tokens of both side by side around the first difference.
    """
    total: int = max(len(report.mine), len(report.theirs))
    if report.first is None:
        start, stop = 0, min(total, 4 * context)
    else:
        start, stop = max(report.first - context, 0), min(report.first + context + 1, total)

    table: Table = Table(box=None, pad_edge=False, show_edge=False, header_style="bold")
    table.add_column("#", justify="right", style="dim")
    table.add_column("tokenizer")
    table.add_column("tokenize")
    for index in range(start, stop):
        mine: Row | None = report.mine[index] if index < len(report.mine) else None
        theirs: Row | None = report.theirs[index] if index < len(report.theirs) else None
        table.add_row(str(index), _cell(mine, theirs), _cell(theirs, mine))

    notes: list[Text] = []
    for who, error in (("tokenizer", report.mine_error), ("tokenize", report.their_error)):
        if error is not None:
            notes.append(Text(f"{who} stopped: {type(error).__name__}: {error}", style="yellow"))

    shown: str = report.src if len(report.src) < 600 else report.src[:600] + "…"
    status: str = report.status
    console.print(Panel(
        Group(
            Syntax(shown, "python", line_numbers=True, word_wrap=True, background_color="default"),
            Divider(style="dim"),
            table,
            *notes,
        ),
        title=f"{title or 'source'}  [{STATUS_STYLE[status]}]{status}[/]",
        title_align="left",
        border_style=STATUS_STYLE[status].split()[-1],
    ))


# sources that are easy to get wrong
CASES: tuple[tuple[str, str], ...] = (
    ("empty", ""),
    ("only a newline", "\n"),
    ("only blanks", "  \n"),
    ("blanks and no newline", "  "),
    ("simple", "x = 1\n"),
    ("no final newline", "x = 1"),
    ("comment at the end", "x = 1  # c"),
    ("comment only", "# only\n"),
    ("comment only, no newline", "# only"),
    ("indent and dedent", "if x:\n    y = 2\n  # c\n\n    z\nw\n"),
    ("two dedents", "if a:\n    if b:\n        x\n\n    # c\ny\n"),
    ("dedent to a middle level", "if a:\n  if b:\n    x\n  y\nz\n"),
    ("dedent at the end", "if x:\n    pass\n"),
    ("dedent at the end, no newline", "if x:\n    pass"),
    ("blank last line with indent", "if x:\n    pass\n    "),
    ("first line indented", "  x\n"),
    ("unindent does not match", "if a:\n    x\n  y\n"),
    ("unindent after a deeper one", "if a:\n  if b:\n      x\n    y\n"),
    ("brackets", "a = (1,\n  2)  # c\n"),
    ("blank and comment in brackets", "(a,\n\n  # c\n b)\n"),
    ("mismatched closer", "(]\n"),
    ("unmatched closer", ")\n"),
    ("unclosed bracket", "(\n"),
    ("continuation", "x = \\\n  1\n"),
    ("continuation then newline", "x = 1 \\\n\n"),
    ("continuation at the end", "x = 1 \\\n"),
    ("numbers", "0x1F 0b1 0o7 1_000 1.5e-3j .5 1. 1if 0_0 00 0777 1e5 1.e5 1.5.3\n"),
    ("numbers with underscores", "0xFFFF_FFFF 0b1_0 0o7_7 1_0j 1_0.5_0e1_0 0x_f\n"),
    ("attribute of a number", "1.__class__ 1..real\n"),
    ("bad hex", "0x\n"),
    ("bad digit", "0b102\n"),
    ("bad underscore", "1__0\n"),
    ("bad exponent", "1e+\n"),
    ("operators", "a ->b :=c ... != <> ** **= //= >>= <<= @= ~ ! $ ? `\n"),
    ("strings", "b'x' rb'y' Rb'z' u'q' BR'e' 'a' \"b\" '' \"\"\n"),
    ("triple quoted", "'''a\nb''' \"\"\"c\"\"\"\n"),
    ("backslash in strings", "'a\\\nb' \"a\\\\\" '\\''\n"),
    ("unterminated string", "x = 'abc\n"),
    ("unterminated triple", "x = '''abc\n"),
    ("f-string", "f'a{x!r:>{w}}b'\n"),
    ("f-string, doubled braces", "f'a{{b}}c{x}{{'\n"),
    ("f-string, named escape", "f'\\N{DIGIT ONE}\\{x}\\n'\n"),
    ("f-string, specs", "f'{x:}' f'{x:{y}{z}}' f'{x!r}' f'{x:>{w}5}' f'{d:%H:%M}'\n"),
    ("f-string, nested", 'f\'{f"{y}"}\'\n'),
    ("f-string, expressions", "f'{a[1:2]} {(lambda: 1)()} {x!=y} {x=}'\n"),
    ("f-string, triple with newline", "f'''a\n{x}\n{\ny\n}'''\n"),
    ("f-string, raw", "rf'{x}\\n' fr'\\{{' Rf'{{}}'\n"),
    ("f-string, line continuation", "f'a\\\nb'\n"),
    ("f-string, lone brace", "f'}'\n"),
    ("f-string, open field", "f'{'\n"),
    ("t-string", "t'q{y}' tr'\\{x}' T'''a{b}'''\n"),
    ("names", "ñame a€ a·b ☃ async await lambda\n"),
    ("semicolons", "x = 1; y = 2\n"),
    ("tabs", "if 1:\n\tx\n    y\n"),
    ("windows newlines", "x = 1\r\ny = 2\r\n"),
    ("form feed", "\x0cx\n"),
)


def run_cases() -> bool:
    """
    Compare the curated sources and show one line each.
    """
    console.print(Divider("curated sources", style="cyan"))
    table: Table = Table(box=None, header_style="bold", pad_edge=False)
    table.add_column("source", no_wrap=True)
    table.add_column("tokens", justify="right")
    table.add_column("status")
    table.add_column("detail", overflow="fold")

    failures: list[tuple[str, Report]] = []
    for name, src in CASES:
        report: Report = compare(src)
        detail: str = ""
        if report.first is not None:
            detail = f"#{report.first}: {report.mine[report.first].string!r} ≠ {report.theirs[report.first].string!r}"
        elif report.mine_error is not None and report.status != "both fail":
            detail = f"{type(report.mine_error).__name__}: {report.mine_error}"
        elif report.their_error is not None and report.status != "both fail":
            detail = f"tokenize: {type(report.their_error).__name__}: {report.their_error}"
        table.add_row(name, str(len(report.theirs)), Text(report.status, style=STATUS_STYLE[report.status]), detail)
        if not report.ok:
            failures.append((name, report))
    console.print(table)

    for name, report in failures:
        explain(report, title=name)
    console.print(f"[bold]{len(CASES) - len(failures)}/{len(CASES)}[/] curated sources agree with tokenize\n")
    return not failures


def _stdlib_files(limit: int) -> list[Path]:
    root: Path = Path(sysconfig.get_paths()["stdlib"])
    files: list[Path] = sorted(root.rglob("*.py"))
    if limit < 0 or limit >= len(files):
        return files
    step: float = len(files) / limit
    return [files[int(i * step)] for i in range(limit)]


def _summary(counts: dict[str, int], noun: str) -> None:
    table: Table = Table(box=None, header_style="bold", pad_edge=False)
    table.add_column("result")
    table.add_column(noun, justify="right")
    for status in STATUS_STYLE:
        if status in counts:
            table.add_row(Text(status, style=STATUS_STYLE[status]), str(counts[status]))
    console.print(table)


def _progress() -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )


def run_files(files: Sequence[Path], title: str, *, show: int = 3) -> bool:
    """
    Compare the files, with a progress bar and a summary.
    """
    console.print(Divider(title, style="cyan"))
    counts: dict[str, int] = {}
    tokens: int = 0
    seconds: list[float] = [0.0, 0.0]
    unreadable: int = 0
    bad: list[tuple[Path, Report]] = []

    with _progress() as progress:
        task = progress.add_task("reading", total=len(files))
        for path in files:
            progress.update(task, description=f"[dim]{path.name[:40]:<40}[/]")
            try:
                with std.open(path) as handle:
                    src: str = handle.read()
            except (SyntaxError, UnicodeError, OSError):
                unreadable += 1
                progress.advance(task)
                continue
            report: Report = compare(src)
            counts[report.status] = counts.get(report.status, 0) + 1
            tokens += len(report.theirs)
            seconds[0] += report.seconds[0]
            seconds[1] += report.seconds[1]
            if not report.ok:
                bad.append((path, report))
            progress.advance(task)

    _summary(counts, "files")
    if unreadable:
        console.print(f"[dim]{unreadable} files could not be read[/]")
    if tokens:
        console.print(
            f"{tokens:,} tokens   tokenizer {seconds[0]:.2f}s ({tokens / max(seconds[0], 1e-9):,.0f}/s)   "
            f"tokenize {seconds[1]:.2f}s ({tokens / max(seconds[1], 1e-9):,.0f}/s)\n"
        )

    for path, report in bad[:show]:
        explain(report, title=str(path))
    if len(bad) > show:
        console.print(f"[dim]… and {len(bad) - show} more that differ[/]\n")
    return not bad


# ---------------------------------------------------------------------------------------------------- pickling

SAMPLE: str = (
    "import os\n"
    "\n"
    "class A:\n"
    "    def f(self, x=(1,\n"
    "                    2)):\n"
    "        # comment\n"
    "        return f'{x!r:>{self.w}} {{ok}}' + t'''a\n{x}'''\n"
    "\n"
    "    y = 0x1F + 1_000\n"
    "z = 'tail'"
)


def run_pickle() -> bool:
    """
    Stop a tokenizer after every token, pickle it with every protocol and copy it, and check that the copies go on
    making the same tokens. This is what the scopes are for: the indentation and the f-string are in the scopes.
    """
    console.print(Divider("pickling and copying", style="cyan"))
    expected: list[Tok] = list(tokenize(SAMPLE))
    table: Table = Table(box=None, header_style="bold", pad_edge=False)
    table.add_column("how")
    table.add_column("stopped after every token", justify="right")
    table.add_column("status")

    ok: bool = True
    ways: list[tuple[str, Callable[[Tk], Tk]]] = [
        *((f"pickle, protocol {n}", lambda tk, n=n: pickle.loads(pickle.dumps(tk, n))) for n in range(6)),
        ("copy.copy", copy.copy),
        ("copy.deepcopy", copy.deepcopy),
    ]
    for name, clone in ways:
        good: int = 0
        for stop in range(len(expected) + 1):
            tk: Tk = tokenize(SAMPLE)
            for _ in range(stop):
                next(tk)
            try:
                rest: list[Tok] = list(clone(tk))
            except Exception as err:  # a clone that cannot be made is a failure
                console.print(f"[red]{name} after {stop} tokens: {type(err).__name__}: {err}[/]")
                break
            if expected[stop:] == rest:
                good += 1
        passed: bool = good == len(expected) + 1
        ok &= passed
        status: str = "match" if passed else "mismatch"
        table.add_row(name, f"{good}/{len(expected) + 1}", Text(status, style=STATUS_STYLE[status]))
    console.print(table)
    console.print()
    return ok


# ---------------------------------------------------------------------------------------------------- fuzzing

PIECES: tuple[str, ...] = (
    "x", "foo_bar", "ñame", "if", "else", "1", "0x1F", "1_000", "1.5e-3j", ".5", "1.", "1e5", "0b1", "0o7",
    "'s'", '"d"', "''", "'''m\nl'''", '"""q"""', "b'x'", "rb'\\d'", "u'u'", "'a\\\nb'", "'a\\'b'",
    "f'a{x}b'", "f'{x!r:>{w}}'", "f'{{}}'", "f'{x:}'", "f'{a[1:2]}'", 'f"{a["k"]}"', "f'''a\n{x}'''", "rf'\\{x}'",
    "f'{x=}'", "f'{x:{y}{z}}'", "t'{y}'", "T'a{{'",
    "(", ")", "[", "]", "{", "}", "(\n", "\n)", ",", ":", ";", "=", "==", "+", "-", "->", ":=", "...", "**=", "@", "!=",
    "<>", "~", "!", "$", "?", "`", ".", "<<=", "//", "%",
    "#c", "# c\\", "\\\n", " ", "  ", "   ", "\n", "\n\n",
)
GARBAGE: tuple[str, ...] = ("'", '"', "{", "}", "\\", "0x", "1_", "1e+", "0b2", "f'", "f'{", "'''", "\x00", "£")


def _generate(rng: random.Random) -> str:
    lines: list[str] = []
    depth: int = 0
    for _ in range(rng.randint(1, 8)):
        depth = max(0, depth + rng.choice((-1, 0, 0, 0, 1)))
        indent_: str = " " * (4 * depth + rng.choice((0, 0, 0, 0, 1, 2)))
        pool: tuple[str, ...] = PIECES if rng.random() < 0.9 else PIECES + GARBAGE
        pieces: list[str] = [rng.choice(pool) for _ in range(rng.randint(0, 6))]
        glue: str = rng.choice((" ", " ", "", "  "))
        lines.append(indent_ + glue.join(pieces))
    return "\n".join(lines) + rng.choice(("\n", "\n", "\n", "", "\n\n", " "))


def _shrink(src: str, status: str) -> str:
    """
    Remove characters while the source keeps failing the same way.
    """
    progress: bool = True
    while progress:
        progress = False
        for size in (8, 4, 2, 1):
            index: int = 0
            while index < len(src):
                candidate: str = src[:index] + src[index + size:]
                if candidate != src and compare(candidate).status == status:
                    src, progress = candidate, True
                else:
                    index += size
    return src


def run_fuzz(count: int, seed: int, *, show: int = 3) -> bool:
    """
    Compare random sources, and shrink the ones that differ.
    """
    console.print(Divider(f"fuzzing {count} sources, seed {seed}", style="cyan"))
    rng: random.Random = random.Random(seed)
    counts: dict[str, int] = {}
    failing: dict[str, str] = {}
    with _progress() as progress:
        task = progress.add_task("fuzzing", total=count)
        for _ in range(count):
            src: str = _generate(rng)
            report: Report = compare(src)
            counts[report.status] = counts.get(report.status, 0) + 1
            if not report.ok:
                failing.setdefault(src, report.status)
            progress.advance(task)

    _summary(counts, "sources")

    shrunk: dict[str, str] = {}
    for src, status in failing.items():
        shrunk.setdefault(_shrink(src, status), status)
        if len(shrunk) >= show:
            break
    for small in sorted(shrunk, key=len):
        explain(compare(small), title="shrunk from a random source")
    return not failing


# ---------------------------------------------------------------------------------------------------- main

def main(src: str | None = None, /) -> int:
    """
    Compare the tokenizer with tokenize.

    :param src: A source to compare and show token by token, or ``None`` for the whole report: the curated sources, the
        pickling, ``STDLIB_FILES`` files of the standard library and ``FUZZ_SOURCES`` random sources
    :return: ``0`` if everything agrees with tokenize, else ``1``
    """
    if src is not None:
        report: Report = compare(src)
        explain(report, title="source", context=40)
        return 0 if report.ok else 1

    results: list[bool] = [run_cases(), run_pickle()]
    if STDLIB_FILES:
        results.append(run_files(_stdlib_files(STDLIB_FILES), f"standard library, {STDLIB_FILES} files"))
    if FUZZ_SOURCES:
        results.append(run_fuzz(FUZZ_SOURCES, FUZZ_SEED))
    console.print("[bold green]all agree with tokenize[/]" if all(results) else "[bold red]there are differences[/]")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
