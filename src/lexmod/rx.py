r"""
Rx
~~

Hashable, picklable wrapper around :mod:`regex` patterns.

A :class:`Regex` pairs the pattern source with its *fully resolved* flags, so two instances are equal exactly when they
have the same source and the same flags, whatever way they were built. Compiled patterns are cached and shared.

Regexes combine into new ones: ``|`` alternates them, ``+`` joins them one after the other, and
:meth:`~Regex.optional`, :meth:`~Regex.many`, :meth:`~Regex.some` and :meth:`~Regex.repeat` quantify them.

:func:`coerce` turns anything a pattern can be written as into a :class:`Regex`: a :data:`RegexLike`, which is a regex,
a :data:`PatternLike` (a source or a compiled pattern) or a ``(pattern, flags)`` pair.

```python
regex = Regex(r"\w+")                 # str source: UNICODE by default
regex = Regex(rb"\w+")                # bytes source: ASCII by default
regex = Regex(r"\w+", RegexFlag.I)    # extra flags, defaults still applied
regex = Regex(compiled_pattern)       # keeps the pattern's own flags

regex.re, regex.flags, regex.pattern  # source, resolved flags, compiled

regex = Regex(r"\d") | r"[a-f]"        # either alternative, the first tried first
regex = Regex(r"\d+") + r"\.\d+"       # one after the other
regex = Regex(r"\w").some()            # one or more times
regex = Regex(r"\w").repeat(2, None)   # two or more times
```
"""
import dataclasses
import functools

import regex
from regex import RegexFlag, Pattern

from typing import overload

lazy from collections.abc import Callable
lazy from typing import Final, Literal, Self

type PatternLike[AnyStr: (str, bytes)] = AnyStr | Pattern[AnyStr]
"""
A pattern source (``str`` or ``bytes``) or an already compiled pattern.
"""

type RegexLike[AnyStr: (str, bytes)] = Regex[AnyStr] | PatternLike[AnyStr] | tuple[PatternLike[AnyStr], int | RegexFlag]
"""
Anything :func:`coerce` turns into a :class:`Regex`: a :class:`Regex`, a :data:`PatternLike`, or a ``(pattern,
flags)`` pair.
"""


_cache_maxsize: Final[int] = 512
"""
How many compiled patterns are remembered, the same as the standard ``re`` module. A pattern that is dropped is only
compiled again if it is asked for again, since every :class:`Regex` holds its own.
"""


@functools.lru_cache(maxsize=_cache_maxsize)
def _compile_pattern[AnyStr: (str, bytes)](re: AnyStr, flags: RegexFlag, /) -> Pattern[AnyStr]:
    """
    Compile ``re`` with ``flags``, reusing a remembered pattern if there is one.

    The flags are passed to :func:`regex.compile` as given, without resolving defaults, so the pattern is remembered
    under exactly ``(re, flags)``.

    :param re: Pattern source.
    :param flags: Flags to compile with.
    :return: The compiled pattern, the same object for equal arguments while it is remembered.
    """
    return regex.compile(re, flags)


_encodings: Final[RegexFlag] = RegexFlag.UNICODE | RegexFlag.ASCII | RegexFlag.LOCALE
"""
Flags that select how characters are classified, mutually exclusive.
"""

_versions: Final[RegexFlag] = RegexFlag.V0 | RegexFlag.V1
"""
Flags that select the :mod:`regex` behavior version, mutually exclusive.
"""

_global_only: Final[RegexFlag] = (
    RegexFlag.BESTMATCH
    | RegexFlag.ENHANCEMATCH
    | RegexFlag.POSIX
    | RegexFlag.REVERSE
    | RegexFlag.DEBUG
    | RegexFlag.TEMPLATE
    | _versions
)
"""
Flags that apply to a whole pattern and cannot be scoped to a group.
"""

_scoped_letters: Final[dict[RegexFlag, str]] = {
    RegexFlag.IGNORECASE: "i",
    RegexFlag.MULTILINE: "m",
    RegexFlag.DOTALL: "s",
    RegexFlag.VERBOSE: "x",
    RegexFlag.WORD: "w",
    RegexFlag.FULLCASE: "f",
    RegexFlag.ASCII: "a",
    RegexFlag.LOCALE: "L",
    RegexFlag.UNICODE: "u",
}
"""
The inline letter of each flag that can be scoped to a group.
"""

type Greed = Literal["greedy", "lazy", "possessive"]
"""
How much a quantifier takes: as much as possible, as little as possible, or as much as possible without giving any back.
"""

_greed_suffixes: Final[dict[Greed, str]] = {"greedy": "", "lazy": "?", "possessive": "+"}
"""
The text that follows a quantifier for each :data:`Greed`.
"""

_absolute_references: Final[Pattern[str]] = regex.compile(r"\\\\|\\[1-9]|\\g<\d|\(\?\(\d|\(\?\d|\(\?R\)")
"""
Finds the constructs that refer to a group by its absolute number (``\\1``, ``\\g<1>``, ``(?(1)...)``, ``(?1)``,
``(?R)``), and escaped backslashes, so that a ``\\\\1`` is not taken for one.
"""


def _resolve_flags[AnyStr: (str, bytes)](re: AnyStr, /, flags: int | RegexFlag = 0) -> RegexFlag:
    """
    Complete ``flags`` with the defaults a pattern needs.

    - If no encoding flag is set, ``UNICODE`` is added for ``str`` sources and ``ASCII`` for ``bytes`` sources.
    - If no version flag is set, :data:`regex.DEFAULT_VERSION` is added.
    - If the resulting version is ``V1``, ``FULLCASE`` is added too, since ``V1`` turns full case-folding on by default.

    Flags already set are never removed.

    :param re: Pattern source, only used to tell ``str`` from ``bytes``.
    :param flags: Flags requested by the caller.
    :return: The resolved flags.
    """
    if not flags & _encodings:
        flags |= RegexFlag.UNICODE if isinstance(re, str) else RegexFlag.ASCII
    if not flags & _versions:
        flags |= RegexFlag(regex.DEFAULT_VERSION)
    if flags & RegexFlag.V1:
        flags |= RegexFlag.FULLCASE
    return RegexFlag(flags)


@dataclasses.dataclass(init=False, slots=True, frozen=True)
class Regex[AnyStr: (str, bytes)]:
    """
    An immutable, hashable regular expression: its source and resolved flags.

    Construction accepts a ``str`` or ``bytes`` source, or a compiled pattern, and always resolves the flags (see
    :func:`_resolve_flags`), so ``Regex("a") == Regex("a", RegexFlag.UNICODE | RegexFlag.V0)`` under the default
    version. Equality and hashing use only ``re`` and ``flags``; the compiled ``pattern`` is derived from them and
    shared through a cache.

    Instances pickle as ``(class, re, flags)`` and are recompiled on load, so the pickle stays small and the compiled
    pattern is shared again.

    The quantifying methods repeat the whole regex as one group, so a capturing group inside it keeps only the value of
    its last repetition.

    :ivar re: The pattern source, ``str`` or ``bytes``.
    :ivar flags: The resolved flags the pattern is compiled with.
    :ivar pattern: The compiled pattern, excluded from ``repr``, equality and hashing.
    """
    re: AnyStr
    flags: RegexFlag
    pattern: Pattern[AnyStr] = dataclasses.field(
        init=False,
        repr=False,
        hash=False,
        compare=False,
    )

    def __new__(
            cls,
            re: AnyStr | Pattern[AnyStr],
            /,
            flags: int | RegexFlag = 0
    ) -> Self:
        """
        Build a regex from a source or a compiled pattern.

        When ``re`` is a compiled pattern, its source is used and the flags it was compiled with, apart from the ones a
        plain compile of that source gets anyway, are added to ``flags``. An encoding or version flag given in ``flags``
        replaces the pattern's own encoding or version flag, and ``FULLCASE`` goes with a ``V1`` it came with.

        :param re: Pattern source or compiled pattern.
        :param flags: Extra flags, completed with the defaults of :func:`_resolve_flags`.
        :raises TypeError: If ``re`` is neither ``str``, ``bytes`` nor a compiled pattern, as raised by
            :func:`regex.compile`.
        """
        if isinstance(re, Pattern):
            # A plain compile of the source also carries the flags written inline in it, which must not be inherited
            plain: RegexFlag = RegexFlag(_compile_pattern(re.pattern, _resolve_flags(re.pattern)).flags)
            inherited: RegexFlag = RegexFlag(re.flags & ~plain)
            if flags & _encodings:
                inherited &= ~_encodings
            if flags & _versions:
                if inherited & RegexFlag.V1:
                    inherited &= ~RegexFlag.FULLCASE
                inherited &= ~_versions
            flags |= inherited
            re = re.pattern
        self: Self = object.__new__(cls)
        object.__setattr__(self, "re", re)
        object.__setattr__(self, "flags", _resolve_flags(self.re, flags))
        object.__setattr__(self, "pattern", _compile_pattern(self.re, self.flags))
        return self

    @staticmethod
    def __restore__(cls: type[Regex[AnyStr]], re: AnyStr, flags: RegexFlag, /) -> Regex[AnyStr]:
        """
        Rebuild a regex from its pickled state.

        Flags are trusted to be resolved already and are not completed again; only the compiled pattern is recreated,
        through the cache.

        :param cls: The class to instantiate.
        :param re: Pattern source.
        :param flags: Resolved flags, as stored in :attr:`flags`.
        :return: A regex equal to the one that was pickled.
        """
        self: Regex[AnyStr] = object.__new__(cls)
        object.__setattr__(self, "re", re)
        object.__setattr__(self, "flags", flags)
        object.__setattr__(self, "pattern", _compile_pattern(self.re, self.flags))
        return self

    def __reduce__(self) -> tuple[
        Callable[[type[Regex[AnyStr]], AnyStr, RegexFlag], Regex[AnyStr]],
        tuple[type[Self], AnyStr, RegexFlag],
    ]:
        """
        Pickle support: reduce to ``(class, re, flags)``.

        The compiled pattern is not part of the state, it is rebuilt by :meth:`__restore__` when loading.

        :return: A ``(callable, args)`` pair for :func:`pickle`.
        """
        return self.__restore__, (self.__class__, self.re, self.flags)

    def __or__(self, other: RegexLike[AnyStr], /) -> Regex[AnyStr]:
        """
        Alternate with ``other``, trying ``self`` first: ``Regex("a") | "b"``.

        ``other`` is converted with :func:`coerce`. Returns ``NotImplemented`` if it is not a :data:`RegexLike` or
        mixes ``str`` and ``bytes`` with ``self``.

        :param other: The alternative tried second.
        :return: A regex matching either alternative, built by :func:`_alternate`.
        :raises ValueError: As raised by :func:`_alternate`.
        """
        try:
            other = coerce(other)
        except TypeError:
            return NotImplemented
        if isinstance(other.re, str) is not isinstance(self.re, str):
            return NotImplemented
        return _alternate(self, other)

    def __ror__(self, other: RegexLike[AnyStr], /) -> Regex[AnyStr]:
        """
        Alternate with ``other``, trying ``other`` first: ``"a" | Regex("b")``.

        ``other`` is converted with :func:`coerce`. Returns ``NotImplemented`` if it is not a :data:`RegexLike` or
        mixes ``str`` and ``bytes`` with ``self``.

        :param other: The alternative tried first.
        :return: A regex matching either alternative, built by :func:`_alternate`.
        :raises ValueError: As raised by :func:`_alternate`.
        """
        try:
            other = coerce(other)
        except TypeError:
            return NotImplemented
        if isinstance(other.re, str) is not isinstance(self.re, str):
            return NotImplemented
        return _alternate(other, self)

    def __add__(self, other: RegexLike[AnyStr], /) -> Regex[AnyStr]:
        """
        Join with ``other``, ``self`` first: ``Regex("a") + "b"``.

        ``other`` is converted with :func:`coerce`. Returns ``NotImplemented`` if it is not a :data:`RegexLike` or
        mixes ``str`` and ``bytes`` with ``self``.

        :param other: The part matched second.
        :return: A regex matching both parts in order, built by :func:`_concatenate`.
        :raises ValueError: As raised by :func:`_concatenate`.
        """
        try:
            other = coerce(other)
        except TypeError:
            return NotImplemented
        if isinstance(other.re, str) is not isinstance(self.re, str):
            return NotImplemented
        return _concatenate(self, other)

    def __radd__(self, other: RegexLike[AnyStr], /) -> Regex[AnyStr]:
        """
        Join with ``other``, ``other`` first: ``"a" + Regex("b")``.

        ``other`` is converted with :func:`coerce`. Returns ``NotImplemented`` if it is not a :data:`RegexLike` or
        mixes ``str`` and ``bytes`` with ``self``.

        :param other: The part matched first.
        :return: A regex matching both parts in order, built by :func:`_concatenate`.
        :raises ValueError: As raised by :func:`_concatenate`.
        """
        try:
            other = coerce(other)
        except TypeError:
            return NotImplemented
        if isinstance(other.re, str) is not isinstance(self.re, str):
            return NotImplemented
        return _concatenate(other, self)

    def optional(self, *, mode: Greed = "greedy") -> Regex[AnyStr]:
        """
        Match ``self`` zero or one time: ``?``.

        :param mode: How much the quantifier takes.
        :return: The quantified regex, built by :func:`_quantify`.
        """
        return _quantify(self, "?", mode)

    def many(self, *, mode: Greed = "greedy") -> Regex[AnyStr]:
        """
        Match ``self`` zero or more times: ``*``.

        :param mode: How much the quantifier takes.
        :return: The quantified regex, built by :func:`_quantify`.
        """
        return _quantify(self, "*", mode)

    def some(self, *, mode: Greed = "greedy") -> Regex[AnyStr]:
        """
        Match ``self`` one or more times: ``+``.

        :param mode: How much the quantifier takes.
        :return: The quantified regex, built by :func:`_quantify`.
        """
        return _quantify(self, "+", mode)

    @overload
    def repeat(self, count: int, /, *, mode: Greed = "greedy") -> Regex[AnyStr]: ...

    @overload
    def repeat(self, minimum: int, maximum: int | None, /, *, mode: Greed = "greedy") -> Regex[AnyStr]: ...

    def repeat(self, *bounds: int | None, mode: Greed = "greedy") -> Regex[AnyStr]:
        """
        Match ``self`` a counted number of times, both ends inclusive.

        - ``repeat(n)``: exactly ``n`` times, ``{n}``.
        - ``repeat(m, n)``: from ``m`` to ``n`` times, ``{m,n}``.
        - ``repeat(m, None)``: ``m`` or more times, ``{m,}``.

        :param bounds: The counts, in one of the shapes above.
        :param mode: How much the quantifier takes.
        :return: The quantified regex, built by :func:`_quantify`.
        :raises TypeError: If ``bounds`` has none of the shapes above, or a count is a ``bool``.
        :raises ValueError: If a count is negative.
        :raises regex.error: If the minimum is greater than the maximum, as raised by :func:`regex.compile`.
        """
        if any(isinstance(bound, bool) for bound in bounds):
            raise TypeError(f"repeat counts must be int, not bool: {bounds!r}")
        if any(isinstance(bound, int) and bound < 0 for bound in bounds):
            raise ValueError(f"repeat counts must not be negative: {bounds!r}")
        match bounds:
            case (int(count),):
                quantifier: str = "{%d}" % count
            case (int(minimum), None):
                quantifier = "{%d,}" % minimum
            case (int(minimum), int(maximum)):
                quantifier = "{%d,%d}" % (minimum, maximum)
            case _:
                raise TypeError(
                    f"expected repeat(count), repeat(minimum, maximum) or repeat(minimum, None), got {bounds!r}"
                )
        return _quantify(self, quantifier, mode)


def _scoped[AnyStr: (str, bytes)](x: Regex[AnyStr], /) -> AnyStr:
    """
    Wrap the source of ``x`` in a group that sets its scoped flags.

    Flags written inline in the source stay in the source and end with the group. A newline precedes the closing
    parenthesis when the pattern is verbose.

    :param x: The regex to wrap.
    :return: The wrapped source, ``str`` or ``bytes`` like ``x.re``.
    """
    letters: str = "".join(letter for flag, letter in _scoped_letters.items() if x.flags & flag)
    # A trailing verbose comment would otherwise swallow the ")"
    end: str = "\n)" if x.pattern.flags & RegexFlag.VERBOSE else ")"
    if isinstance(x.re, str):
        return f"(?{letters}:{x.re}{end}"
    return b"(?" + letters.encode() + b":" + x.re + end.encode()


def _quantify[AnyStr: (str, bytes)](x: Regex[AnyStr], quantifier: str, mode: Greed, /) -> Regex[AnyStr]:
    """
    Apply ``quantifier`` to ``x`` as a whole, followed by the suffix of ``mode``.

    The source is wrapped by :func:`_scoped`, and the result is compiled with the whole-pattern flags of ``x``.

    :param x: The regex to quantify.
    :param quantifier: The quantifier text, such as ``"*"`` or ``"{2,5}"``.
    :param mode: How much the quantifier takes.
    :return: The quantified regex.
    """
    suffix: str = quantifier + _greed_suffixes[mode]
    re = _scoped(x) + (suffix if isinstance(x.re, str) else suffix.encode())
    return Regex(re, RegexFlag(x.pattern.flags & _global_only))


def _shared_global[AnyStr: (str, bytes)](first: Regex[AnyStr], second: Regex[AnyStr], /) -> RegexFlag:
    """
    Return the whole-pattern flags of ``first`` and ``second``, which must be the same.

    :param first: One regex.
    :param second: The other regex.
    :return: Their whole-pattern flags (see :data:`_global_only`), inline ones included.
    :raises ValueError: If the two differ in them.
    """
    first_global: RegexFlag = RegexFlag(first.pattern.flags & _global_only)
    second_global: RegexFlag = RegexFlag(second.pattern.flags & _global_only)
    if first_global != second_global:
        raise ValueError(f"regexes differ in whole-pattern flags: {first_global!r} and {second_global!r}")
    return first_global


def _alternate[AnyStr: (str, bytes)](first: Regex[AnyStr], second: Regex[AnyStr], /) -> Regex[AnyStr]:
    """
    Build a regex that tries ``first``, then ``second``.

    The result is a branch reset group, ``(?|...|...)``, holding each source wrapped by :func:`_scoped`, so each
    alternative keeps its flags and its group numbers. It is compiled with the whole-pattern flags both share.

    :param first: The alternative tried first.
    :param second: The alternative tried second.
    :return: The combined regex.
    :raises ValueError: If the alternatives differ in whole-pattern flags (see :data:`_global_only`), inline ones
        included, or if a named group would get a different number in the result.
    """
    shared: RegexFlag = _shared_global(first, second)
    if isinstance(first.re, str):
        re = f"(?|{_scoped(first)}|{_scoped(second)})"
    else:
        re = b"(?|" + _scoped(first) + b"|" + _scoped(second) + b")"
    result: Regex[AnyStr] = Regex(re, shared)
    for alternative in (first, second):
        for name, number in alternative.pattern.groupindex.items():
            if result.pattern.groupindex[name] != number:
                raise ValueError(
                    f"group {name!r} would be renumbered from {number} to {result.pattern.groupindex[name]}"
                )
    return result


def _has_absolute_reference[AnyStr: (str, bytes)](x: Regex[AnyStr], /) -> bool:
    """
    Tell whether the source of ``x`` refers to a group by its absolute number.

    The search is textual: a construct inside a character class or a verbose comment counts too.

    :param x: The regex to search.
    :return: Whether :data:`_absolute_references` finds a reference other than an escaped backslash.
    """
    source: str = x.re if isinstance(x.re, str) else x.re.decode("latin-1")
    return any(found.group() != "\\\\" for found in _absolute_references.finditer(source))


def _concatenate[AnyStr: (str, bytes)](first: Regex[AnyStr], second: Regex[AnyStr], /) -> Regex[AnyStr]:
    """
    Build a regex that matches ``first``, then ``second``.

    Each source is wrapped by :func:`_scoped`, so each part keeps its flags. The groups of ``second`` are numbered
    after those of ``first``. The result is compiled with the whole-pattern flags both share.

    :param first: The part matched first.
    :param second: The part matched second.
    :return: The joined regex.
    :raises ValueError: If the parts differ in whole-pattern flags (see :data:`_global_only`), inline ones included,
        if both define a group with the same name, or if ``first`` has groups and ``second`` refers to a group by its
        absolute number (see :data:`_absolute_references`).
    """
    shared: RegexFlag = _shared_global(first, second)
    if names := sorted(first.pattern.groupindex.keys() & second.pattern.groupindex.keys()):
        raise ValueError(f"both parts define the groups {names!r}")
    if first.pattern.groups and _has_absolute_reference(second):
        raise ValueError(
            "the second part refers to a group by number, which would shift by %d" % first.pattern.groups
        )
    return Regex(_scoped(first) + _scoped(second), shared)


def coerce[AnyStr: (str, bytes)](x: RegexLike[AnyStr], /) -> Regex[AnyStr]:
    """
    Turn any :data:`RegexLike` into a :class:`Regex`.

    - A :class:`Regex` is returned as is.
    - A ``str``, ``bytes`` or compiled pattern is wrapped with no extra flags.
    - A ``(pattern, flags)`` pair is wrapped with those flags.

    :param x: The value to convert.
    :return: The resulting regex.
    :raises TypeError: If ``x`` has none of the shapes above.
    """
    match x:
        case Regex() as re:
            return re
        case str() | bytes() | Pattern() as re:
            return Regex(re)
        case str() | bytes() | Pattern() as re, int() | RegexFlag() as flags:
            return Regex(re, flags)
        case _:
            raise TypeError(f"expected a pattern, a regex or a (pattern, flags) pair, got {type(x).__qualname__}")


__all__ = (
    'RegexLike',
    'PatternLike',
    'Greed',
    'Regex',
    'coerce',
)
