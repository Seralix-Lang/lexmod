"""
Tokenizer
~~~~~~~~~

Reading a source text token by token with a stack of scopes, and rebuilding the text from tokens with
:func:`untokenize`.
"""
import builtins
import contextlib
import dataclasses
import itertools
import typing
from collections.abc import Iterator
from copy import copy
from enum import Enum
from typing import NamedTuple

lazy from collections.abc import Generator, Iterable
lazy from typing import Literal, Final

lazy import regex
lazy from regex import Match, RegexFlag

lazy from .. import rx
lazy from ..rules.lexicogrammar import Lexicon, Rule, Skip
lazy from ..rx import PatternLike, Regex
lazy from .cursor import Cursor
lazy from .token import Token

Null: Final[Literal[Null]] = sentinel('Null')  # type: ignore[type-hints]


class Lexis[Type: Enum, Data: (str, bytes)](NamedTuple):
    """
    The lexicons of a scope.

    :ivar legal: The rules for valid text
    :ivar illegal: The rules for text that is not valid, tried when no legal rule matches
    """
    legal: Lexicon[Type, Data]
    illegal: Lexicon[Type, Data]


class Void[Data: (str, bytes)](NamedTuple):
    """
    An empty match that was already used, so its rule is not tried again at the same span.

    :ivar re: The regex of the rule
    :ivar side: ``0`` for the legal lexicon, ``1`` for the illegal one
    :ivar span: The span of the empty match
    """
    re: Regex[Data]
    side: Literal[0, 1]
    span: tuple[int, int]


@dataclasses.dataclass(slots=True, frozen=True, eq=False)
class Ctx[Type: Enum, Data: (str, bytes)]:
    """
    A scope: its lexicons and the empty matches already used in it.

    :ivar lexis: The lexicons of the scope
    :ivar voids: The empty matches already used in the scope
    """
    lexis: Lexis[Type, Data]
    voids: set[Void[Data]] = dataclasses.field(default_factory=set)

    def __copy__(self) -> Ctx[Type, Data]:
        """
        A copy that shares the lexicons but has its own set of empty matches.
        """
        return Ctx(self.lexis, self.voids.copy())


type State[Type: Enum, Data: (str, bytes)] = tuple[
    type[Enum] | None,
    Data,
    int,
    int,
    int,
    list[Ctx[Type, Data]],
]


class Tokenizer[Type: Enum, Data: (str, bytes)](Iterator[Token[Type, Data]]):
    """
    Iterator over the tokens of a source text.

    The usual way to get one is ``lexer.tokenize(src)``, which sets up the lexicons for you. Build a tokenizer directly
    to read with lexicons of your own.

    The innermost scope, a pair of legal and illegal lexicons, decides what matches. Positions refer to the sanitized
    source, where each tab is four spaces and the bell, backspace, vertical tab, form feed and carriage return
    characters are removed, so a lone carriage return does not end a line.

    A tokenizer keeps its position in itself, so every thread needs a tokenizer of its own. Lexicons can be shared by
    tokenizers in different threads, but a grammar must not be edited while a tokenizer is being made from it. A
    tokenizer can be pickled and copied together with its scopes, as long as the hooks of its rules can be pickled
    too, which rules out lambdas.

    ```python
        for token in lexer.tokenize(src):
            ...
    ```
    """

    # ------------------------------------------------------------------ construction

    def __init__(
            self,
            src: Data,
            /,
            legal: Lexicon[Type, Data],
            illegal: Lexicon[Type, Data] | None = None,
    ) -> None:
        """
        :param src: The source, ``str`` or ``bytes``
        :param legal: The lexicon of the rules for valid text
        :param illegal: The lexicon of the rules for text that is not valid, or ``None`` for the malformed rules of
            ``legal`` if it is a lexer, and no rules otherwise
        :raises TypeError: If ``src`` is not ``str`` or ``bytes``, or a lexicon is not a :class:`Lexicon` of patterns of
            the type of ``src``
        """
        self._enm: type[Enum] | None = None
        self._src: Data
        match src:
            case str():
                self._src = regex.sub(  # type: ignore[bad-argument-type]
                    r"(?P<esc>[\a\b\v\f\r])|(?P<tab>\t)",
                    lambda match: " " * (match.group("tab") and 4 or 0),
                    src
                )
            case bytes():
                self._src = regex.sub(  # type: ignore[bad-argument-type]
                    rb"(?P<esc>[\a\b\v\f\r])|(?P<tab>\t)",
                    lambda match: b" " * (match.group("tab") and 4 or 0),
                    src
                )
            case _:
                raise TypeError(f"expected str or bytes source, got {type(src).__qualname__}")
        self._pos: int = 0
        self._row: int = 1
        self._col: int = 1
        self._stack: list[Ctx[Type, Data]] = []
        self._checkpoints: int = 0
        self.enter(legal, illegal)

    # ------------------------------------------------------------------ properties

    @property
    def enm(self) -> type[Enum]:
        """
        The enum of the token types, which is ``Enum`` until the first token decides it.
        """
        if self._enm is None:
            return Enum
        return self._enm

    @property
    def cls(self) -> type[Data]:
        """
        The class of the source, ``str`` or ``bytes``.
        """
        return type(self._src)

    @property
    def src(self) -> Data:
        """
        The sanitized source.
        """
        return self._src

    @property
    def pos(self) -> int:
        """
        The offset of the next character to read.
        """
        return self._pos

    @property
    def endpos(self) -> int:
        """
        The offset where the source ends.
        """
        return len(self._src)

    @property
    def cursor(self) -> Cursor:
        """
        The line and column of the position, both starting at 1.
        """
        return Cursor(self._row, self._col)

    @property
    def ctx(self) -> Ctx[Type, Data]:
        """
        The innermost scope.
        """
        return self._stack[-1]

    @property
    def speculating(self) -> bool:
        """
        Whether the tokenizer is inside a :meth:`checkpoint`, so the tokens it makes are thrown away when the block
        ends. A hook can do what must happen only once when it is ``False``.
        """
        return self._checkpoints > 0

    # ------------------------------------------------------------------ scopes

    # noinspection protected-member
    def enter(
            self,
            legal: Lexicon[Type, Data],
            illegal: Lexicon[Type, Data] | None = None,
            /
    ) -> None:
        """
        Enter a scope, where ``legal`` and ``illegal`` decide what matches until :meth:`leave`.

        The illegal rules are tried only when no legal rule matches.

        :param legal: The lexicon of the rules for valid text
        :param illegal: The lexicon of the rules for text that is not valid, or ``None`` for the malformed rules of
            ``legal`` if it is a lexer, and no rules otherwise
        :raises TypeError: If a lexicon is not a :class:`Lexicon` or has patterns of another type than the source
        """
        if not isinstance(legal, Lexicon):
            raise TypeError(f"legal must be a lexicon, got {type(legal).__qualname__}")
        if illegal is not None and not isinstance(illegal, Lexicon):
            raise TypeError(f"illegal must be a lexicon or None, got {type(illegal).__qualname__}")

        if illegal is None:
            try:
                illegal = getattr(legal, "malformed")  # in case legal is a lexer
            except AttributeError:
                illegal = Lexicon()

        for name, lexicon in (("legal", legal), ("illegal", illegal)):
            if lexicon._cls is not None and lexicon._cls is not self.cls:
                raise TypeError(
                    f"expected {name} lexicon of {self.cls.__qualname__} patterns, "
                    f"got {lexicon._cls.__qualname__} patterns"
                )

        self._stack.append(
            Ctx(Lexis(legal.freeze(), illegal.freeze()))
        )

    def leave(self) -> None:
        """
        Leave the innermost scope, back to the one before it.

        :raises RuntimeError: If there is no :meth:`enter` to undo
        """
        if len(self._stack) == 1:
            raise RuntimeError("cannot leave the lexicons the tokenizer started with, there is no enter() to undo")
        self._stack.pop()

    @contextlib.contextmanager
    def using(
            self,
            legal: Lexicon[Type, Data],
            illegal: Lexicon[Type, Data] | None = None,
            /
    ) -> Generator[None]:
        """
        Enter a scope for the length of a ``with`` block, and leave it after.

        Every scope entered inside the block and not left is left with it, so a hook that calls :meth:`enter` cannot
        leave the tokenizer in the wrong scope.

        ```python
            with tokenizer.using(string_rules):
                ...  # the tokens here come from string_rules
        ```

        :param legal: The lexicon of the rules for valid text
        :param illegal: The lexicon of the rules for text that is not valid, as in :meth:`enter`
        :raises TypeError: If a lexicon is not a :class:`Lexicon` or has patterns of another type than the source
        :raises RuntimeError: If the block left more scopes than it entered
        """
        depth: int = len(self._stack)
        self.enter(legal, illegal)
        try:
            yield
        finally:
            if len(self._stack) < depth:
                raise RuntimeError("the block left more scopes than it entered")
            del self._stack[depth:]

    # ------------------------------------------------------------------ reading and moving

    @typing.overload
    def scan(self, re: Regex[Data], /) -> Match[Data] | None:  # type: ignore[inconsistent-overload]
        """
        Match a regex at the current position, without moving.

        :param re: The regex to match
        :return: The match, or ``None`` if the text at the position does not match
        """

    @typing.overload
    def scan(  # type: ignore[inconsistent-overload]
            self,
            re: PatternLike[Data],
            /,
            flags: int | RegexFlag = 0,
    ) -> Match[Data] | None:
        """
        Match a pattern at the current position, without moving.

        :param re: The pattern to match
        :param flags: The flags of the pattern
        :return: The match, or ``None`` if the text at the position does not match
        """

    def scan(
            self,
            re: Regex[Data] | PatternLike[Data],
            /,
            flags: int | RegexFlag = Null,  # type: ignore[bad-assignment]
    ) -> Match[Data] | None:
        """
        Match a pattern at the current position, without moving.

        Use :meth:`move` to consume the match.

        :param re: The pattern to match, a regex or anything that can become one
        :param flags: The flags of the pattern, not allowed with a regex since it has its own
        :return: The match, or ``None`` if the text at the position does not match
        :raises TypeError: If ``flags`` is given with a regex or is not an int, or the pattern is not of the source's
            type
        """
        if isinstance(re, Regex):
            if flags is not Null:
                raise TypeError("flags cannot be given with a Regex, it already has its own")
            return re.pattern.match(self.src, self.pos, self.endpos)  # type: ignore[no-matching-overload]

        if flags is Null:
            flags = 0
        if not isinstance(flags, int) or isinstance(flags, bool):
            raise TypeError(f"flags must be an int, got {type(flags).__qualname__}")

        if not isinstance((re := rx.coerce((re, flags))).re, self.cls):
            raise TypeError(f"expected a {self.cls.__qualname__} pattern, got {type(re.re).__qualname__}")

        return self.scan(re)

    def move(self, match: Match[Data], /) -> None:
        """
        Consume a match, moving the position, line and column to its end.

        :param match: A match that starts at the current position, as :meth:`scan` returns
        """
        nl: Data = "\n" if isinstance(self.src, str) else b"\n"  # type: ignore[bad-assignment]
        if nls := self.src.count(nl, *match.span()):
            self._col = 1
        self._row += nls
        self._col += match.end() - max(self.src.rfind(nl, *match.span()) + 1, match.start())
        self._pos = match.end()

    def mint(self, match: Match[Data], /, type: Type) -> Token[Type, Data]:
        """
        Consume a match as a token.

        :param match: A match that starts at the current position, as :meth:`scan` returns
        :param type: The type of the token
        :return: The token, with the text, span, head and tail of the match
        """
        head: Cursor = self.cursor
        self.move(match)
        tail: Cursor = self.cursor
        return Token(
            type=type,
            data=match.group(),
            span=match.span(),
            head=head,
            tail=tail,
        )

    # ------------------------------------------------------------------ state

    def __getstate__(self) -> State[Type, Data]:
        """
        The state for pickling and copying: enum, source, position, line, column and a copy of the scopes. The open
        checkpoints are not part of it.
        """
        return (
            self._enm,
            self._src,
            self._pos,
            self._row,
            self._col,
            list(map(copy, self._stack)),
        )

    def __setstate__(self, state: State[Type, Data], /) -> None:
        """
        Take the state that :meth:`__getstate__` gave. The tokenizer that takes it is not inside a checkpoint.
        """
        self._load(state)
        self._checkpoints = 0

    def _load(self, state: State[Type, Data], /) -> None:
        """
        Put back the enum, source, position, line, column and scopes of a state, and leave the open checkpoints as they
        are.
        """
        (
            self._enm,
            self._src,
            self._pos,
            self._row,
            self._col,
            self._stack,
        ) = state

    @contextlib.contextmanager
    def checkpoint(self) -> Generator[None]:
        """
        Put the tokenizer back as it was when the ``with`` block ends, whether it raised or not. While the block runs,
        :attr:`speculating` is ``True``.

        ```python
            with tokenizer.checkpoint():
                ahead = [next(tokenizer), next(tokenizer)]  # the tokenizer is back where it started after this
        ```
        """
        state: State[Type, Data] = self.__getstate__()
        self._checkpoints += 1
        try:
            yield
        finally:
            try:
                self._load(state)
            finally:
                self._checkpoints -= 1

    # ------------------------------------------------------------------ generation

    def _next_match(self) -> tuple[Regex[Data], Literal[0, 1], Match[Data]]:
        """
        Find the match that decides the next token: the best legal one, else the best illegal one.

        An empty match is passed over if its rule already matched nothing at that span.

        :return: The regex, the side of its lexicon (0 for legal, 1 for illegal) and the match
        :raises LookupError: If nothing matches
        """
        for side, lexicon in enumerate(self.ctx.lexis):
            for re, match in lexicon.match(self.src, self.pos, self.endpos):
                if Void(re, side, match.span()) in self.ctx.voids:  # type: ignore[bad-argument-type]
                    continue
                return re, side, match  # type: ignore[bad-return]

        raise LookupError(f"no rule matches {self.src[self.pos:self.pos + 1]!r} at position {self.pos}")

    def _eval_rule(self, rule: Rule[Type, Data], match: Match[Data]) -> Token[Type, Data] | None:
        """
        Apply a rule to its match, with its type and hooks.

        A rule with a type makes its token with it, and its ``on_match`` can only keep that type or skip the match. A
        rule without a type gets its token or type from ``on_match``. ``on_token`` may replace the result.

        :param rule: The rule of the match
        :param match: The match
        :return: The token, or ``None`` if the match is skipped
        :raises TypeError: If a hook returns something it must not, ``on_match`` returns ``None`` for a rule without a
            type, or ``on_match`` returns a token or a type for a rule with one
        :raises RuntimeError: If the rule has an ``on_token`` hook but nothing to make a token from
        """
        token: Token[Type, Data] | None = None
        type: Type | None = rule.type

        if rule.on_match is not None:
            match result := rule.on_match(self, match):  # type: ignore[calling-non-callable]
                case _ if result is Skip:
                    return None
                case Token() | Enum() if rule.type is not None:
                    raise TypeError(
                        f"on_match returned {result!r} but the rule already has the type {rule.type!r}, "
                        f"return None to use it or give the rule no type"
                    )
                case Token() as token:
                    pass
                case Enum() as type:
                    pass
                case _ if result is not None:
                    raise TypeError(
                        f"on_match must return a token, an enum member, Skip, or None, "
                        f"got {builtins.type(result).__qualname__}"
                    )

        if token is None:
            if type is not None:
                token = self.mint(match, type=type)  # type: ignore[bad-argument-type]
            elif rule.on_match is not None:
                raise TypeError(
                    "on_match returned None but the rule has no type to mint, return Skip to drop the match"
                )
            elif rule.on_token is not None:
                raise RuntimeError("rule has an on_token hook but no type or on_match to make a token for it")
            else:
                return None

        if rule.on_token is not None:
            match result := rule.on_token(self, token):  # type: ignore[calling-non-callable, bad-argument-type]
                case Token() as token:
                    pass
                case Enum() as type:
                    token = token._replace(type=type)  # type: ignore[unresolved-references]
                case _ if result is Skip:
                    return None
                case _ if result is not None:
                    raise TypeError(
                        f"on_token must return a token, an enum member, Skip, or None, "
                        f"got {builtins.type(result).__qualname__}"
                    )

        return token

    def __next__(self) -> Token[Type, Data]:
        """
        Read the next token, consuming the skipped matches before it.

        :return: The token
        :raises SyntaxError: If there is text left and no rule matches it
        :raises TypeError: If a hook returns something it must not, or a token does not have an enum member as type or
            text of the type of the source
        :raises StopIteration: If the source is read to the end and no rule has an empty match left there
        """
        while True:
            try:
                re, side, match = self._next_match()
            except LookupError:
                if self.pos == self.endpos:
                    raise StopIteration from None
                raise SyntaxError(
                    f"no rule matches {self.src[self.pos:self.pos + 1]!r} at line {self._row}, column {self._col}"
                ) from None

            ctx = self.ctx  # a hook may enter or leave scopes
            if match.start() == match.end():
                ctx.voids.add(Void(re, side, match.span()))
            else:
                ctx.voids.clear()

            pos, token = self.pos, self._eval_rule(ctx.lexis[side][re][0], match)

            if self.pos == pos:  # neither mint nor a hook moved
                self.move(match)

            if token is None:
                continue

            if not isinstance(token.type, self.enm):
                raise TypeError(f"expected a {self.enm.__qualname__} member as type, got {token.type!r}")
            if not isinstance(token.data, self.cls):
                raise TypeError(
                    f"expected {self.cls.__qualname__} data, got {type(token.data).__qualname__}"
                )

            if self._enm is None:
                self._enm = type(token.type)
            return token

        raise StopIteration  # NOQA: Unreachable


@typing.overload
def untokenize[Type: Enum, Data: (str, bytes)](  # type: ignore[inconsistent-overload]
        tokens: Iterable[Token[Type, Data]],
        /,
) -> Data:
    """
    Rebuild source text from tokens.

    :param tokens: The tokens in source order, all ``str`` or all ``bytes``
    :return: The text, with skipped text as blanks
    :raises ValueError: If ``tokens`` is empty, out of order or overlapping
    :raises TypeError: If the token data is not all ``str`` or all ``bytes``, or the token types are not members of one
        enum
    """


@typing.overload
def untokenize[Type: Enum, Data: (str, bytes)](  # type: ignore[inconsistent-overload]
        tokens: Iterable[Token[Type, Data]],
        default: Data,
        /,
) -> Data:
    """
    Rebuild source text from tokens, or return ``default`` if there are none.

    :param tokens: The tokens in source order, all ``str`` or all ``bytes``
    :param default: What to return if ``tokens`` is empty
    :return: The text, with skipped text as blanks
    :raises ValueError: If the tokens are out of order or overlapping
    :raises TypeError: If the token data is not all ``str`` or all ``bytes``, or the token types are not members of one
        enum
    """


def untokenize[Type: Enum, Data: (str, bytes)](
        tokens: Iterable[Token[Type, Data]],
        default: Data = Null,  # type: ignore[bad-assignment]
        /,
) -> Data:
    """
    Rebuild source text from tokens.

    Each token's text goes where its position says it was, with newlines and spaces filling the gaps between tokens.
    Text the tokenizer skipped, such as whitespace and comments, comes back as blanks, so the result has the layout of
    the source but not always its text. Only the position of a token is used for spacing, so a token whose data was
    changed by a hook keeps the gap that followed the original.

    ```python
        tokens = lexer.tokenize("1 + # sum\\n 2")  # whitespace and comments are skipped
        untokenize(tokens)                          # "1 +\\n 2"
        untokenize([], "")                          # ""
    ```

    :param tokens: The tokens in source order, all holding ``str`` or all ``bytes``
    :param default: What to return if ``tokens`` is empty, since no token says whether the text is ``str`` or ``bytes``.
    :return: The text, of the type of the tokens' data.
    :raises ValueError: If ``tokens`` is empty and there is no ``default``, or the tokens are not in source order or
        overlap.
    :raises TypeError: If a token holds data that is not ``str`` or ``bytes``, or the data of the tokens is of both
        types, or a token has a type that is not a member of the enum of the first token.
    """
    if (token := next(stream := iter(tokens), None)) is None:
        if default is not Null:
            return default
        raise ValueError("no tokens and no default to return")

    if not isinstance(token.data, (str, bytes)):
        raise TypeError(f"expected str or bytes data, got {type(token.data).__qualname__}")

    if not isinstance(token.type, Enum):
        raise TypeError(f"expected an enum member as type, got {token.type!r}")

    enm: type[Enum] = type(token.type)
    cls: type[Data] = type(token.data)

    blank: Data = cls()
    space: Data
    newline: Data
    space, newline = (" ", "\n") if isinstance(token.data, str) else (b" ", b"\n")  # type: ignore[bad-assignment]

    row: int = 1
    col: int = 1

    def write(token: Token[Type, Data], /) -> Data:
        """
        Write a token, with the newlines and spaces that lead to it from the one before.

        :param token: The next token
        :return: The text to add
        :raises TypeError: If the token's data or type is not of the same kind as the first token's
        :raises ValueError: If the token starts before the end of the previous one
        """
        nonlocal row, col

        if not isinstance(token.data, cls):
            raise TypeError(f"expected {cls.__qualname__} data, got {type(token.data).__qualname__}")
        if not isinstance(token.type, enm):
            raise TypeError(f"expected a {enm.__qualname__} member as type, got {token.type!r}")

        prefix = blank
        col = token.head.row == row and col or 1

        if (row_diff := token.head.row - row) > 0:
            prefix += newline * row_diff
        elif row_diff < 0:
            raise ValueError(f"token at line {token.head.row} comes after line {row}")

        if (col_diff := token.head.col - col) > 0:
            prefix += space * col_diff
        elif col_diff < 0:
            raise ValueError(f"token at {row}:{token.head.col} overlaps the one before, which ends at column {col}")

        row, col = token.tail
        return prefix + token.data

    return blank.join(map(write, itertools.chain((token,), stream)))  # type: ignore[bad-return]


__all__ = (
    'Tokenizer',
    'untokenize',
)
