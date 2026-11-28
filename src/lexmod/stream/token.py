"""
Token
~~~~~

A piece of source text with its type and where it was found.
"""
import typing
from typing import NamedTuple

lazy from enum import Enum

lazy from .cursor import Cursor


@typing.final
class Token[Type: Enum, Data: (str, bytes)](NamedTuple):
    """
    A piece of the source text with its type and position.

    A token is an immutable tuple: it can be unpacked, compared and pickled like any tuple, and a changed copy is made
    with ``token._replace(...)``. Positions refer to the sanitized source of the tokenizer, which can differ from the
    text it was given, so they are only meant to be used against :attr:`Tokenizer.src`.

    :ivar type: The member of the token enum that classifies the text.
    :ivar data: The matched text, ``str`` or ``bytes`` like the source.
    :ivar span: The ``(start, end)`` offsets of the text in the source, with ``end`` excluded.
    :ivar head: The line and column of the first character.
    :ivar tail: The line and column right after the last character, which is where the next token starts if nothing was
        skipped in between.
    """
    type: Type
    data: Data
    span: tuple[int, int]
    head: Cursor
    tail: Cursor


__all__ = (
    'Token',
)