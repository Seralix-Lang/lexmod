"""
Cursor
~~~~~~

A position in the source as a line and a column.
"""
import typing
from typing import NamedTuple


@typing.final
class Cursor(NamedTuple):
    """
    A position in the source text, as a line and a column.

    Both start at 1. The column counts characters from the start of its line, so a tab counts as the four spaces the
    tokenizer turns it into. A cursor is a ``(row, col)`` tuple: it can be unpacked, compared and ordered like one, and
    a later position in the text is always the greater cursor.

    :ivar row: The line, starting at 1.
    :ivar col: The column in the line, starting at 1.
    """
    row: int
    col: int


__all__ = (
    'Cursor',
)