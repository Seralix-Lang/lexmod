"""
Lexer
~~~~~

A grammar that also holds the rules for malformed text, and makes tokenizers from itself.
"""
import typing

from ..stream.tokenizer import Tokenizer
from .lexicogrammar import Grammar, Lexicon

lazy from enum import Enum
lazy from typing import Self


class Lexer[Type: Enum, Data: (str, bytes)](Grammar[Type, Data]):
    """
    A grammar with a second grammar, :attr:`malformed`, for the text that no rule of its own matches.

    The rules of the lexer are the legal ones. A tokenizer tries the rules of :attr:`malformed` only where no legal rule
    matches, so the mistakes a source is likely to have become tokens instead of errors. It is copied, deep copied and
    pickled like a :class:`Grammar`, with its malformed rules.

    Combining a lexer with ``|``, ``&``, ``|=`` or ``&=`` combines its malformed rules too, with the same operator, when
    the other side is a lexer. A lexicon that is not a lexer has no malformed rules, so it leaves the malformed rules of
    the lexer as they are. :meth:`freeze` and :meth:`unfreeze` give a plain :class:`Lexicon` and :class:`Grammar`
    without the malformed rules, which are frozen apart with ``lexer.malformed.freeze()``. A lexer is equal to another
    lexer that has the same rules and the same malformed rules, and to nothing else.

    ```python
    lexer = Lexer[Kind, str]()
    lexer.rule(r"[0-9]+", Kind.NUMBER)
    lexer.malformed.rule(r".", Kind.ERROR)

    for token in lexer.tokenize("12 ?"):
        ...
    ```
    """
    @property
    def malformed(self) -> Grammar[Type, Data]:
        """
        The grammar of the rules for malformed text, with the pattern type of the lexer.

        :raises RuntimeError: If the lexer has no rules yet, so there is no pattern type
        """
        if self._cls is None:
            raise RuntimeError("the lexer has no rules yet, so its malformed rules have no pattern type")
        self._sync()
        return self._malformed

    def __init__(self) -> None:
        """
        Make a lexer with no rules and no malformed rules.
        """
        super().__init__()
        self._malformed: Grammar[Type, Data] = Grammar()

    def _sync(self) -> None:
        """
        Give the malformed grammar the pattern type of the lexer, if it has no rules, which is when it can change.
        """
        if not self._malformed:
            self._malformed._cls = self._cls

    def tokenize(self, src: Data, /) -> Tokenizer[Type, Data]:
        """
        Make a tokenizer that reads a source with this lexer.

        :param src: The source, of the same type as the patterns of the lexer
        :return: The tokenizer, which has not read anything yet
        :raises RuntimeError: If the lexer has no rules yet
        :raises TypeError: If the source is not of the type of the patterns
        """
        if self._cls is None:
            raise RuntimeError("the lexer has no rules yet, so it cannot tokenize")
        if not isinstance(src, self._cls):
            raise TypeError(f"expected a {self._cls.__qualname__} source, got {type(src).__qualname__}")
        return Tokenizer(src, self)

    def __copy__(self) -> Self:
        """
        A shallow copy: it has its own mappings and its own malformed grammar, and the rules and patterns are shared.
        """
        cpy: Self = super().__copy__()  # type: ignore[bad-assignment]
        cpy._malformed = self._malformed.__copy__()
        return cpy

    def __deepcopy__(self, memo: dict[int, object], /) -> Self:
        """
        A deep copy: the patterns and the rules are copied too, the malformed grammar included, and the functions in
        them are shared.
        """
        cpy: Self = super().__deepcopy__(memo)  # type: ignore[bad-assignment]
        cpy._malformed = self._malformed.__deepcopy__(memo)
        return cpy

    @typing.override
    def __eq__(self, other: object, /) -> bool:
        """
        Whether another lexer has the same rules and ranks, and the same malformed rules and ranks. A lexicon that is
        not a lexer is never equal to a lexer, as it has no malformed rules to compare.
        """
        if isinstance(other, Lexer):
            return super().__eq__(other) and self._malformed == other._malformed
        if isinstance(other, Lexicon):
            return False
        return NotImplemented

    @typing.override
    def __or__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Combine the rules of two lexicons, and the malformed rules too if ``other`` is a lexer. For a pattern in both,
        the rule and the rank of ``other`` win. The result is a lexer, with the malformed rules of ``self`` if ``other``
        is not a lexer.

        :param other: The lexicon to combine with
        :raises TypeError: If the pattern types differ
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        cpy: Self = super().__or__(other)  # type: ignore[bad-assignment]
        cpy._malformed = self._malformed.__copy__()
        if isinstance(other, Lexer) and other._malformed:
            cpy._sync()
            cpy._malformed |= other._malformed
        return cpy

    @typing.override
    def __and__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Keep the patterns that both lexicons have, and the malformed patterns that both lexers have if ``other`` is a
        lexer. The result is a lexer, with the malformed rules of ``self`` if ``other`` is not a lexer.

        :param other: The lexicon to intersect with
        :raises TypeError: If the pattern types differ
        :raises ValueError: If a pattern has another rule or rank in each lexicon, or in each malformed grammar
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        cpy: Self = super().__and__(other)  # type: ignore[bad-assignment]
        cpy._malformed = self._malformed.__copy__()
        if isinstance(other, Lexer):
            if cpy._malformed and other._malformed:
                cpy._malformed &= other._malformed
            else:
                cpy._malformed = Grammar()
        return cpy

    @typing.override
    def __ior__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Add the rules of another lexicon, and its malformed rules too if it is a lexer, as ``|`` does but in place.
        Nothing changes if it raises.

        :param other: The lexicon to add, which should not change meanwhile
        :raises TypeError: If the pattern types differ
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        if isinstance(other, Lexer) and other._malformed:
            self._sync()
            self._malformed | other._malformed  # raises before anything changes
            super().__ior__(other)
            self._malformed |= other._malformed
        else:
            super().__ior__(other)
        return self

    @typing.override
    def __iand__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Keep only the patterns another lexicon has too, and only the malformed patterns both have if it is a lexer, as
        ``&`` does but in place. Nothing changes if it raises.

        :param other: The lexicon to intersect with, which should not change meanwhile
        :raises TypeError: If the pattern types differ
        :raises ValueError: If a pattern has another rule or rank in each lexicon, or in each malformed grammar
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        if isinstance(other, Lexer) and self._malformed and other._malformed:
            self._malformed & other._malformed  # raises before anything changes
            super().__iand__(other)
            self._malformed &= other._malformed
        else:
            super().__iand__(other)
            if isinstance(other, Lexer):
                self._malformed.clear()
        return self


__all__ = (
    'Lexer',
)