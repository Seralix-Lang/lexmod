from ..stream.tokenizer import Tokenizer
from .lexicogrammar import Grammar

lazy from enum import Enum
lazy from typing import Self


class Lexer[Type: Enum, Data: (str, bytes)](Grammar[Type, Data]):
    @property
    def malformed(self) -> Grammar[Type, Data]:
        if self._cls is None:
            raise RuntimeError("the lexer has no rules yet, so its malformed rules have no pattern type")
        if self._malformed._cls is None:
            self._malformed._cls = self._cls
        return self._malformed

    def __init__(self) -> None:
        super().__init__()
        self._malformed = Grammar()

    def tokenize(self, src: Data, /) -> Tokenizer[Type, Data]:
        if self._cls is None:
            raise ...
        if not isinstance(src, self.cls):
            raise ...
        return Tokenizer(src, self)

    def __copy__(self) -> Self:
        cpy: Self = super().__copy__()  # type: ignore[bad-assignment]
        cpy._malformed = self._malformed.__copy__()
        return cpy

    def __deepcopy__(self, memo: dict[int, object], /) -> Self:
        cpy: Self = super().__deepcopy__(memo)  # type: ignore[bad-assignment]
        cpy._malformed = self._malformed.__deepcopy__(memo)
        return cpy