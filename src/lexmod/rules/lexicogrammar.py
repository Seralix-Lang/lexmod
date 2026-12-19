"""
Lexicogrammar
~~~~~~~~~~~~~

The rules a tokenizer matches with: a read-only :class:`Lexicon` from patterns to their rules and ranks, the
:class:`Grammar` that is built by adding rules and frozen into a lexicon, and the ``Skip`` value of a rule that makes no
token.
"""
import typing
from collections import defaultdict
lazy from threading import Lock

import builtins
import warnings
from collections.abc import Mapping, MutableMapping
from copy import copy, deepcopy
from enum import Enum
from typing import NamedTuple, TypedDict

lazy from collections.abc import Callable, Iterator
lazy from typing import NotRequired, Literal, Final, Self

lazy from regex import Match, RegexFlag

lazy from .. import rx
lazy from ..rx import Regex, RegexLike, PatternLike
lazy from ..stream.token import Token
lazy from ..stream.tokenizer import Tokenizer

type OnMatch[Type: Enum, Data: (str, bytes)] = Callable[
    [Tokenizer[Type, Data], Match[Data]],
    Token[Type, Data] | Type | Skip | None
]
"""
A hook called with the tokenizer and the match of a rule, before the token exists. It returns the token to emit, the
type of the token to emit, ``Skip`` to emit nothing, or ``None`` to use the type of the rule. A token or a type can only
be returned when the rule has no type.
"""

type OnToken[Type: Enum, Data: (str, bytes)] = Callable[
    [Tokenizer[Type, Data], Token[Type, Data]],
    Token[Type, Data] | Type | Skip | None
]
"""
A hook called with the tokenizer and the token a rule made. It returns a replacement token, a replacement type, ``Skip``
to emit nothing, or ``None`` to keep the token.
"""

type RuleLike[Type: Enum, Data: (str, bytes)] = (
    Skip  # type: ignore[type-hints]
    | tuple[Skip, int]  # type: ignore[type-hints]
    | None
    | tuple[None, int]
    | Type
    | tuple[Type, int]
    | Rule[Type, Data]
    | tuple[Rule[Type, Data], int]
    | RuleSpec[Type, Data]
    | tuple[RuleSpec[Type, Data], int]
)
"""
Everything :class:`Grammar` accepts as the value of a pattern: ``Skip``, a type, a :class:`Rule` or a :class:`RuleSpec`,
each optionally paired with a rank. ``None`` is accepted as ``Skip`` but it is not preferred.
"""

Null: Final[Literal[Null]] = sentinel('Null')  # type: ignore[type-hints]


class RuleSpec[Type: Enum, Data: (str, bytes)](TypedDict):
    """
    The fields of a :class:`Rule` as a dictionary, where the fields that are left out are ``None``.

    :ivar type: The type of the tokens the rule makes
    :ivar on_match: The hook called with the match
    :ivar on_token: The hook called with the token
    """

    type: NotRequired[Type | None]
    on_match: NotRequired[OnMatch[Type, Data] | None]
    on_token: NotRequired[OnToken[Type, Data] | None]


class Rule[Type: Enum, Data: (str, bytes)](NamedTuple):
    """
    What to do with the text a pattern matched. A rule with no fields is a skip rule: the text is matched and no token
    is made.

    :ivar type: The type of the tokens the rule makes. With a type, ``on_match`` can only return ``None`` or ``Skip``,
        and ``on_token`` can still replace it
    :ivar on_match: The hook called with the match, before the token exists
    :ivar on_token: The hook called with the token, after it exists
    """

    type: Type | None = None
    on_match: OnMatch[Type, Data] | None = None
    on_token: OnToken[Type, Data] | None = None


class Lexicon[Type: Enum, Data: (str, bytes)](Mapping[Regex[Data], tuple[Rule[Type, Data], int]]):
    """
    A read-only mapping from patterns to their rule and rank, which finds the rules that match a text.

    A pattern is a :class:`Regex` and is looked up by anything :func:`rx.coerce` accepts. All the patterns are of one
    type, ``str`` or ``bytes``, known as :attr:`cls` once there is a rule. Iteration, :attr:`rules` and :attr:`ranks` go
    from the highest rank to the lowest, and in insertion order among equal ranks.

    A lexicon never changes, so it can be shared between threads and tokenizers. It can be copied, deep copied and
    pickled with any protocol, as long as the hooks of its rules can be pickled, which excludes lambdas and local
    functions. Combining two lexicons with ``|`` or ``&`` makes a new one.
    """
    __slots__ = (
        '_cls',
        '_order',
        '_rules',
        '_ranks',
    )

    def _coerce(self, key: RegexLike[Data], /) -> Regex[Data]:
        """
        Make a pattern from a key and check its type.

        :param key: The pattern, in any form :func:`rx.coerce` accepts
        :raises TypeError: If the pattern is not of the type of the patterns of the lexicon
        """
        if not isinstance((re := rx.coerce(key)).re, self._cls or (str, bytes)):
            raise TypeError(
                f"expected a {getattr(self._cls, '__qualname__', 'str or bytes')} pattern, "
                f"got a {type(re.re).__qualname__} pattern"
            )
        return re  # type: ignore[bad-return]

    def _key(self, key: RegexLike[Data], /) -> Regex[Data]:
        """
        Make the pattern of a key to look up. A key that cannot be a pattern of the lexicon, because it is not a pattern
        or is of another pattern type, has no rule, which a lookup reports as a missing key.

        :param key: The pattern, in any form :func:`rx.coerce` accepts
        :raises KeyError: If the key cannot be a pattern of the lexicon
        """
        try:
            return self._coerce(key)
        except TypeError as err:
            raise KeyError(key) from err

    def _ranked(self) -> tuple[Regex[Data], ...]:
        """
        The patterns from the highest rank to the lowest, and in insertion order among equal ranks. It is computed once
        and kept until a rank changes.
        """
        if (order := self._order) is None:
            order = self._order = tuple(sorted(self._ranks, key=self._ranks.__getitem__, reverse=True))
        return order

    def _derive(self, rules: dict[Regex[Data], Rule[Type, Data]], ranks: dict[Regex[Data], int]) -> Self:
        """
        Make a lexicon of the same kind and pattern type with other rules and ranks, which it takes over.
        """
        cpy: Self = self.__class__()
        cpy._cls = self._cls
        cpy._rules = frozendict(rules)
        cpy._ranks = frozendict(ranks)
        return cpy

    def _check(self, other: Lexicon[Type, Data], /) -> None:
        """
        Check that two lexicons have the same pattern type.

        :raises TypeError: If the types differ, or only one of the lexicons has rules
        """
        if other._cls is not self._cls:
            raise TypeError(
                f"cannot combine lexicons of {getattr(self._cls, '__qualname__', 'no')} patterns "
                f"and of {getattr(other._cls, '__qualname__', 'no')} patterns"
            )

    def freeze(self) -> Lexicon[Type, Data]:
        """
        Get a lexicon that never changes, which for a lexicon is itself.
        """
        return self

    def unfreeze(self) -> Grammar[Type, Data]:
        """
        Get a new grammar with the rules and ranks of the lexicon, to edit them. The grammar shares nothing that can
        change with the lexicon, so editing it leaves the lexicon as it is. It is a :class:`Grammar`, whatever the kind
        of the lexicon.
        """
        gr: Grammar[Type, Data] = Grammar()
        gr._cls = self._cls
        gr._rules = dict(self._rules)
        gr._ranks = dict(self._ranks)
        return gr

    def __new__(cls) -> Self:
        self: Self = object.__new__(cls)
        self._cls = None
        self._order = None
        self._rules = frozendict()
        self._ranks = frozendict()
        return self

    def __len__(self) -> int:
        """
        The number of patterns.
        """
        return len(self._rules)

    def __iter__(self) -> Iterator[Regex[Data]]:
        """
        Iterate the patterns from the highest rank to the lowest, and in insertion order among equal ranks.
        """
        yield from self._ranked()

    def __getitem__(self, key: RegexLike[Data], /) -> tuple[Rule[Type, Data], int]:
        """
        Get the rule and the rank of a pattern.

        :param key: The pattern, in any form :func:`rx.coerce` accepts
        :return: The rule and its rank
        :raises KeyError: If the pattern has no rule, which includes a key that is not a pattern of the lexicon's type
        """
        re: Regex[Data] = self._key(key)
        try:
            return self._rules[re], self._ranks[re]
        except KeyError:
            raise KeyError(key) from None

    def __getstate__(self) -> dict[str, object]:
        """
        The state to pickle: the type, the rules and ranks as plain dictionaries, and the attributes of a subclass. The
        order is left out as it is computed again when needed. Pickling with the protocols 0 and 1 needs this, as the
        slots and the frozen dictionaries have no state of their own for them.
        """
        state: dict[str, object] = {'_cls': self._cls, '_rules': dict(self._rules), '_ranks': dict(self._ranks)}
        state.update(getattr(self, '__dict__', {}))
        return state

    def __setstate__(self, state: dict[str, object], /) -> None:
        """
        Restore the state :meth:`__getstate__` made, with frozen rules and ranks.
        """
        state = dict(state)
        self._order = None
        self._rules = frozendict(state.pop('_rules'))  # type: ignore[bad-argument-type]
        self._ranks = frozendict(state.pop('_ranks'))  # type: ignore[bad-argument-type]
        for name, value in state.items():
            setattr(self, name, value)

    def __copy__(self) -> Self:
        """
        A shallow copy: it has its own mappings, and the rules and patterns are shared.
        """
        cpy: Self = self.__class__()
        cpy._cls = self._cls
        cpy._order = self._order
        cpy._rules = copy(self._rules)
        cpy._ranks = copy(self._ranks)
        return cpy

    def __deepcopy__(self, memo: dict[int, object], /) -> Self:
        """
        A deep copy: the patterns and the rules are copied too, and the functions in them are shared.
        """
        memo[id(self)] = (cpy := self.__class__())
        cpy._cls = self._cls
        cpy._order = deepcopy(self._order, memo)
        cpy._rules = deepcopy(self._rules, memo)
        cpy._ranks = deepcopy(self._ranks, memo)
        return cpy

    def __or__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Combine the rules of two lexicons. For a pattern in both, the rule and the rank of ``other`` win. The result is
        of the kind of ``self``.

        :param other: The lexicon to combine with
        :raises TypeError: If the pattern types differ
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        self._check(other)

        rules: dict[Regex[Data], Rule[Type, Data]] = dict(self._rules)
        ranks: dict[Regex[Data], int] = dict(self._ranks)
        rules |= other._rules
        ranks |= other._ranks
        return self._derive(rules, ranks)

    def __and__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Keep the patterns that both lexicons have. The result is of the kind of ``self``.

        :param other: The lexicon to intersect with
        :raises TypeError: If the pattern types differ
        :raises ValueError: If a pattern has another rule or rank in each lexicon
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        self._check(other)

        rules: dict[Regex[Data], Rule[Type, Data]] = {}
        ranks: dict[Regex[Data], int] = {}
        for re in self:
            if re in other:
                if self._rules[re] != other._rules[re] or self._ranks[re] != other._ranks[re]:
                    raise ValueError(f"the pattern {re!r} has another rule or rank in each lexicon")
                rules[re] = self._rules[re]
                ranks[re] = self._ranks[re]
        return self._derive(rules, ranks)

    @property
    def cls(self) -> type[Data]:
        """
        The type of the patterns, ``str`` or ``bytes``.

        It is known when the first rule is added and forgotten when the last rule is removed.

        :raises RuntimeError: If there are no rules, so the type is not known
        """
        if self._cls is None:
            raise RuntimeError("the lexicon has no rules yet, so it has no pattern type")
        return self._cls

    @property
    def rules(self) -> frozendict[Regex[Data], Rule[Type, Data]]:
        """
        The rule of each pattern, from the highest rank to the lowest. It is a new snapshot on every access.
        """
        return frozendict({re: self._rules[re] for re in self._ranked()})

    @property
    def ranks(self) -> frozendict[Regex[Data], int]:
        """
        The rank of each pattern, from the highest to the lowest. It is a new snapshot on every access.
        """
        return frozendict({re: self._ranks[re] for re in self._ranked()})

    def match(
            self,
            src: Data,
            /,
            pos: int | None = None,
            endpos: int | None = None,
            timeout: float | None = None,
            *,
            partial: bool = False,
            concurrent: bool = False,
    ) -> Iterator[tuple[Regex[Data], Match[Data]]]:
        """
        Find the patterns that match at a position, from the best to the worst.

        The best is the highest rank, and among equal ranks the longest match. Patterns of equal rank and length keep
        their insertion order. Every pattern is tried before the first result is yielded.

        :param src: The text to match in
        :param pos: Where to match, ``0`` by default
        :param endpos: Where the text ends for the match, the end of ``src`` by default
        :param timeout: The seconds a pattern may take, with no limit by default
        :param partial: Whether a match that could grow with more text counts, as in ``regex``
        :param concurrent: Whether the patterns may release the GIL, as in ``regex``
        :return: The pattern and its match, for each pattern that matches
        """
        start: int = 0 if pos is None else pos
        stop: int = len(src) if endpos is None else endpos

        leaderboard: dict[int, list[tuple[Regex[Data], Match[Data]]]] = defaultdict(list)

        for re in self._ranked():
            if (match := re.pattern.match(
                    src,
                    start,
                    stop,
                    timeout=timeout,
                    partial=partial,
                    concurrent=concurrent,
            )) is None:
                continue
            leaderboard[self._ranks[re]].append((re, match))

        for rank in sorted(leaderboard, reverse=True):
            yield from sorted(
                leaderboard[rank],
                key=lambda item: item[1].end() - item[1].start(),
                reverse=True,
            )


class Grammar[Type: Enum, Data: (str, bytes)](
        Lexicon[Type, Data],
        MutableMapping[Regex[Data], tuple[Rule[Type, Data], int]],
):
    """
    A lexicon that is built by adding rules, and frozen to be used.

    The first rule sets the type of the patterns, and removing the last rule forgets it. Rules are added by assigning to
    a pattern, or with :meth:`rule`, :meth:`skip` and the decorators :meth:`on_match` and :meth:`on_token`. The rank of
    a pattern is set when it is added, and changed with :meth:`rerank`.

    Adding, removing and :meth:`freeze` hold a lock, so a frozen copy is never made of a half made change. Everything
    else about a grammar is meant for one thread at a time: to share rules, freeze the grammar and share the result. It
    can be copied, deep copied and pickled like a :class:`Lexicon`; the lock is not copied and not pickled, and a new
    one is made.
    """
    @typing.override
    def _derive(self, rules: dict[Regex[Data], Rule[Type, Data]], ranks: dict[Regex[Data], int]) -> Self:
        """
        Make a grammar of the same kind and pattern type with other rules and ranks.
        """
        cpy: Self = self.__class__()
        cpy._cls = self._cls
        cpy._rules = rules
        cpy._ranks = ranks
        return cpy

    @typing.override
    def freeze(self) -> Lexicon[Type, Data]:
        """
        Get a lexicon with the rules and ranks the grammar has now. It does not change when the grammar does, and it can
        be shared between threads. It is a :class:`Lexicon`, not a grammar, whatever the kind of the grammar.
        """
        cpy: Lexicon[Type, Data] = Lexicon()
        with self._lock:
            cpy._cls = self._cls
            cpy._rules = frozendict(self._rules)
            cpy._ranks = frozendict(self._ranks)
        cpy._order = cpy._ranked()
        return cpy

    @typing.override
    def unfreeze(self) -> Grammar[Type, Data]:
        """
        Get a new grammar with the rules and ranks the grammar has now, which is a copy that the grammar and the copy
        can change without affecting each other. It is a plain :class:`Grammar`, whatever the kind of the grammar.
        """
        return self.freeze().unfreeze()

    def __init__(self) -> None:
        self._lock = Lock()
        self._rules = dict()
        self._ranks = dict()

    def __setitem__(self, key: RegexLike[Data], value: RuleLike[Type, Data]) -> None:
        """
        Add the rule of a pattern, or add to the rule it has.

        The value is ``Skip`` for a skip rule, a type, a :class:`Rule`, or a :class:`RuleSpec`, each optionally paired
        with a rank as ``(value, rank)``. A rule with no fields is a skip rule too. ``None`` and ``(None, rank)`` are
        taken as ``Skip`` and warn with a :class:`UserWarning`, as ``Skip`` is the preferred way.

        A new pattern gets the rank given, or ``0``. A pattern that has a rule keeps its rank, which only :meth:`rerank`
        changes. On such a pattern the fields of the value fill the fields the rule does not have yet, and a field the
        rule has cannot be replaced. A skip rule as the value replaces the rule, but a skip rule that is there cannot be
        changed. The rule of a new pattern cannot have an ``on_token`` alone, as it needs a type or an ``on_match`` to
        make the token it is called with.

        :param key: The pattern, in any form :func:`rx.coerce` accepts
        :param value: The rule, with an optional rank
        :raises TypeError: If the pattern is not of the type of the patterns of the grammar, or the value is not a rule
        :raises ValueError: If the pattern is a skip rule already, the value has a field the rule already has, a rank is
            given for a pattern that has a rule, or a new pattern has an ``on_token`` alone
        """
        with self._lock:
            re: Regex[Data] = self._coerce(key)

            rule: Rule[Type, Data]
            rank: int | None = None
            discouraged: bool = False

            match value:
                case _ if value is Skip:
                    rule = Rule()
                case x, int(rank) if x is Skip and not isinstance(rank, bool):
                    rule = Rule()
                case None:
                    rule = Rule()
                    discouraged = True
                case None, int(rank) if not isinstance(rank, bool):
                    rule = Rule()
                    discouraged = True
                case Enum() as type:
                    rule = Rule(type=type)
                case Enum() as type, int(rank) if not isinstance(rank, bool):
                    rule = Rule(type=type)
                case Mapping():
                    rule = Rule(
                        type=value.get("type"),
                        on_match=value.get("on_match"),
                        on_token=value.get("on_token"),
                    )
                case Mapping() as spec, int(rank) if not isinstance(rank, bool):
                    rule = Rule(
                        type=spec.get("type"),
                        on_match=spec.get("on_match"),
                        on_token=spec.get("on_token"),
                    )
                case Rule() as rule:
                    pass
                case Rule() as rule, int(rank) if not isinstance(rank, bool):
                    pass
                case _:
                    raise TypeError(
                        f"expected Skip, a type, a rule or a rule spec, optionally with an int rank, "
                        f"got {builtins.type(value).__qualname__}"
                    )

            match current := self._rules.get(re):
                case None:
                    if rule.on_token is not None and rule.type is None and rule.on_match is None:
                        raise ValueError(
                            f"the pattern {re!r} has no rule yet, so an on_token alone is not enough, "
                            f"give a type or an on_match too"
                        )
                case Rule(
                    type=None,
                    on_match=None,
                    on_token=None,
                ):
                    raise ValueError(f"the pattern {re!r} is already a skip rule, drop it to give it another rule")
                case _:
                    if rank is not None:
                        raise ValueError(
                            f"the pattern {re!r} already has the rank {self._ranks[re]}, use rerank() to change it"
                        )
                    if rule != Rule():
                        if had := [
                            name for name, old, new in zip(Rule._fields, current, rule)  # type: ignore[bad-argument-type]
                            if old is not None and new is not None
                        ]:
                            raise ValueError(
                                f"the pattern {re!r} already has {' and '.join(had)}, "
                                f"only the fields it does not have can be added"
                            )
                        rule = Rule(*(new if old is None else old for old, new in zip(current, rule)))  # type: ignore[bad-argument-type]

            if discouraged:
                warnings.warn("None as a rule is a skip rule, use Skip instead", UserWarning, stacklevel=2)

            if current is None:
                if self._cls is None:
                    self._cls = builtins.type(re.re)  # type: ignore[unreachable-code]
                self._order = None
                self._ranks[re] = rank or 0
            self._rules[re] = rule

    @typing.override
    def __delitem__(self, key: RegexLike[Data], /) -> None:
        """
        Remove the rule of a pattern, and its rank. Removing the last rule makes the grammar forget its pattern type.

        :param key: The pattern, in any form :func:`rx.coerce` accepts
        :raises KeyError: If the pattern has no rule, which includes a key that is not a pattern of the grammar's type
        """
        with self._lock:
            re: Regex[Data] = self._key(key)
            try:
                del self._rules[re]
            except KeyError:
                raise KeyError(key) from None
            del self._ranks[re]
            if not self._rules:
                self._cls = None
            self._order = None

    @typing.override
    def __getstate__(self) -> dict[str, object]:
        """
        The state to pickle, as in :class:`Lexicon` and without the lock.
        """
        state: dict[str, object] = super().__getstate__()
        del state['_lock']
        return state

    @typing.override
    def __setstate__(self, state: dict[str, object], /) -> None:
        """
        Restore the state :meth:`__getstate__` made, with editable rules and ranks and a new lock.
        """
        super().__setstate__(state)
        self._rules = dict(self._rules)
        self._ranks = dict(self._ranks)
        self._lock = Lock()

    def __ior__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Add the rules of another lexicon, as ``|`` does but in place. For a pattern in both, the rule and the rank of
        ``other`` win. Nothing changes if it raises.

        :param other: The lexicon to add, which should not change meanwhile
        :raises TypeError: If the pattern types differ
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        with self._lock:
            self._check(other)
            self._rules |= other._rules
            self._ranks |= other._ranks
            self._order = None
        return self

    def __iand__(self, other: Lexicon[Type, Data], /) -> Self:
        """
        Keep only the patterns another lexicon has too, as ``&`` does but in place. Nothing changes if it raises.
        Removing every rule makes the grammar forget its pattern type.

        :param other: The lexicon to intersect with, which should not change meanwhile
        :raises TypeError: If the pattern types differ
        :raises ValueError: If a pattern has another rule or rank in each lexicon
        """
        if not isinstance(other, Lexicon):
            return NotImplemented  # type: ignore[unreachable-code]
        with self._lock:
            self._check(other)
            for re in self._rules:
                if re in other._rules and (self._rules[re] != other._rules[re] or self._ranks[re] != other._ranks[re]):
                    raise ValueError(f"the pattern {re!r} has another rule or rank in each lexicon")
            for re in [re for re in self._rules if re not in other._rules]:
                del self._rules[re]
                del self._ranks[re]
            if not self._rules:
                self._cls = None
            self._order = None
        return self

    def rule(
            self,
            re: RegexLike[Data],
            type: Type | None = None,
            /,
            on_match: OnMatch[Type, Data] | None = None,
            on_token: OnToken[Type, Data] | None = None,
            *,
            rank: int | None = None,
    ) -> None:
        """
        Add the rule of a pattern, as ``grammar[re] = rule`` does.

        :param re: The pattern
        :param type: The type of the tokens the rule makes
        :param on_match: The hook called with the match
        :param on_token: The hook called with the token
        :param rank: The rank of the pattern, ``0`` for a new pattern if not given
        :raises TypeError: If the pattern is not of the type of the patterns of the grammar
        :raises ValueError: As in :meth:`__setitem__`
        """
        spec: RuleSpec[Type, Data] = RuleSpec()
        if type is not None:
            spec["type"] = type
        if on_match is not None:
            spec["on_match"] = on_match
        if on_token is not None:
            spec["on_token"] = on_token
        self[re] = spec if rank is None else (spec, rank)

    def skip(
            self,
            re: RegexLike[Data],
            /,
            *,
            rank: int | None = None,
    ) -> None:
        """
        Add a skip rule: the text of the pattern is matched and no token is made.

        :param re: The pattern
        :param rank: The rank of the pattern, ``0`` for a new pattern if not given
        :raises TypeError: If the pattern is not of the type of the patterns of the grammar
        :raises ValueError: As in :meth:`__setitem__`
        """
        self[re] = Skip if rank is None else (Skip, rank)

    def on_match(
            self,
            re: RegexLike[Data],
            type: Type | None = None,
            /,
            *,
            rank: int | None = None,
    ) -> Callable[[OnMatch[Type, Data]], OnMatch[Type, Data]]:
        """
        Make a decorator that sets the function it decorates as the ``on_match`` hook of a pattern, and optionally the
        type of its tokens. The function is returned as it is, so decorators can be stacked to use it for several
        patterns.

        :param re: The pattern
        :param type: The type of the tokens the rule makes, which the hook keeps by returning ``None``
        :param rank: The rank of the pattern, ``0`` for a new pattern if not given
        :return: The decorator
        :raises ValueError: When the decorator is applied, as in :meth:`__setitem__`
        """

        def decorator(on_match: OnMatch[Type, Data]) -> OnMatch[Type, Data]:
            spec: RuleSpec[Type, Data] = RuleSpec(on_match=on_match)
            if type is not None:
                spec["type"] = type
            self[re] = spec if rank is None else (spec, rank)
            return on_match

        return decorator

    def on_token(
            self,
            re: RegexLike[Data],
            type: Type | None = None,
            /,
            *,
            rank: int | None = None,
    ) -> Callable[[OnToken[Type, Data]], OnToken[Type, Data]]:
        """
        Make a decorator that sets the function it decorates as the ``on_token`` hook of a pattern, and optionally the
        type of its tokens. The function is returned as it is, so decorators can be stacked to use it for several
        patterns.

        :param re: The pattern
        :param type: The type of the tokens the rule makes
        :param rank: The rank of the pattern, ``0`` for a new pattern if not given
        :return: The decorator
        :raises ValueError: When the decorator is applied, as in :meth:`__setitem__`, which includes a new pattern that
            has no type to make tokens with
        """

        def decorator(on_token: OnToken[Type, Data]) -> OnToken[Type, Data]:
            spec: RuleSpec[Type, Data] = RuleSpec(on_token=on_token)
            if type is not None:
                spec["type"] = type
            self[re] = spec if rank is None else (spec, rank)
            return on_token

        return decorator

    def drop(self, re: PatternLike[Data], /, flags: int | RegexFlag = 0) -> None:
        """
        Remove the rule of a pattern.

        :param re: The pattern to remove
        :param flags: The flags the pattern was added with
        :raises TypeError: If ``re`` is not a pattern
        :raises ValueError: If the pattern has no rule, which includes a pattern of another type than the grammar's
        """
        try:
            del self[re, flags]
        except KeyError:
            raise ValueError(f"pattern {rx.coerce((re, flags))!r} has no rule to drop") from None

    @typing.overload
    def rerank(
            self,
            re: PatternLike[Data],
            /,
            flags: int | RegexFlag = 0,
            *,
            rank: int,
    ) -> None:
        """
        Change the rank of a pattern that has a rule.

        :param re: The pattern
        :param flags: The flags the pattern was added with
        :param rank: The new rank, which is not negative
        :raises TypeError: If the pattern is not of the grammar's pattern type, or the rank is not an int
        :raises ValueError: If the pattern has no rule, or the rank is negative
        """

    @typing.overload
    def rerank(self, re: Regex[Data], /, *, rank: int) -> None:
        """
        Change the rank of a pattern that has a rule.

        :param re: The pattern, with its flags
        :param rank: The new rank, which is not negative
        :raises TypeError: If the pattern is not of the grammar's pattern type, or the rank is not an int
        :raises ValueError: If the pattern has no rule, or the rank is negative
        """

    def rerank(
            self,
            re: Regex[Data] | PatternLike[Data],
            /,
            flags: int | RegexFlag = Null,  # type: ignore[bad-assignment]
            *,
            rank: int,
    ) -> None:
        """
        Change the rank of a pattern that has a rule. The new rank counts from the next match on.

        :param re: The pattern, or a :class:`Regex`, which has its own flags
        :param flags: The flags the pattern was added with, which are not given with a :class:`Regex`
        :param rank: The new rank, which is not negative
        :raises TypeError: If the pattern is not of the grammar's pattern type, the rank is not an int, or flags are
            given with a :class:`Regex`
        :raises ValueError: If the pattern has no rule, or the rank is negative
        """
        if isinstance(re, Regex):
            if flags is not Null:
                raise TypeError("flags cannot be given with a Regex, which has its own")
        else:
            re = Regex(re, flags if flags is not Null else 0)

        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError(f"expected an int rank, got {type(rank).__qualname__}")
        if rank < 0:
            raise ValueError(f"expected a rank that is not negative, got {rank}")

        with self._lock:
            re = self._coerce(re)
            if re not in self._ranks:
                raise ValueError(f"pattern {re!r} has no rule to rerank")
            self._ranks[re] = rank
            self._order = None


Skip: Final[Literal[Skip]] = sentinel('Skip', repr="lexicogrammar.Skip")  # type: ignore[type-hints]
"""
The value of a pattern whose text is matched and skipped: no token is made.
"""


__all__ = (
    'Lexicon',
    'Grammar',
    'Skip'
)
