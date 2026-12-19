# **lexmod**

**Modal lexing for Python.** Build tokenizers from regular expressions, and switch grammars as the input changes:
inside strings, comments, template fields or indented blocks.

Most regex lexers have one flat list of rules. Real languages don't: the inside of an f-string, its format spec, a
comment or an indented block each lex differently, and they nest. In lexmod a rule's hook can *enter* another lexicon
and *leave* it again, so the tokenizer carries a stack of scopes. Looking ahead is safe too: a checkpoint puts back
everything, the scopes included, and a tokenizer can be pickled or copied at any token.

How far that goes: `examples/python_tokenizer.py` is a complete **Python 3.15 tokenizer** built with lexmod, with
f-strings, t-strings, INDENT and DEDENT, that makes the same tokens at the same positions as CPython's own `tokenize`.

```
pip install lexmod
```

lexmod needs **Python 3.15+** and installs [`regex`](https://pypi.org/project/regex/). [`rich`](https://pypi.org/project/rich/)
is optional: `pip install "lexmod[rich]"` adds it, for the output of the example.

## Quickstart

```python
from enum import Enum, auto
from lexmod.rules.lexer import Lexer

class Kind(Enum):
    NAME = auto()
    NUMBER = auto()
    OP = auto()

lexer = Lexer[Kind, str]()
lexer.skip(r"\s+")
lexer.rule(r"[A-Za-z_]\w*", Kind.NAME)
lexer.rule(r"\d+", Kind.NUMBER)
lexer.rule(r"[-+*/=()]", Kind.OP)

for token in lexer.tokenize("total = (a + 42)"):
    print(token.type.name, repr(token.data), token.head, token.tail)
```

```
NAME 'total' Cursor(row=1, col=1) Cursor(row=1, col=6)
OP '=' Cursor(row=1, col=7) Cursor(row=1, col=8)
OP '(' Cursor(row=1, col=9) Cursor(row=1, col=10)
NAME 'a' Cursor(row=1, col=10) Cursor(row=1, col=11)
OP '+' Cursor(row=1, col=12) Cursor(row=1, col=13)
NUMBER '42' Cursor(row=1, col=14) Cursor(row=1, col=16)
OP ')' Cursor(row=1, col=16) Cursor(row=1, col=17)
```

lexmod has no top level exports: each class is imported from the module that defines it.

| Module                       | Names                                    |
|------------------------------|------------------------------------------|
| `lexmod.rules.lexer`         | `Lexer`                                  |
| `lexmod.rules.lexicogrammar` | `Grammar`, `Lexicon`, `Skip`             |
| `lexmod.stream.tokenizer`    | `Tokenizer`, `untokenize`                |
| `lexmod.stream.token`        | `Token`                                  |
| `lexmod.stream.cursor`       | `Cursor`                                 |
| `lexmod.rx`                  | `Regex`, `RegexLike`, `PatternLike`, `coerce` |

## Tokens

A `Token` is an immutable tuple that knows where it came from:

| Field  | Meaning                                                       |
|--------|---------------------------------------------------------------|
| `type` | A member of your token enum                                   |
| `data` | The matched text, `str` or `bytes` like the source            |
| `span` | 0-based `(start, end)` offsets into the source, `end` excluded |
| `head` | `Cursor(row, col)`, 1-based, of the first character           |
| `tail` | `Cursor(row, col)` right after the last character             |

Positions refer to the *sanitized* source of the tokenizer: tabs are four spaces, and the bell, backspace, vertical
tab, form feed and carriage return characters are removed, so a lone carriage return does not end a line.

## Rules

A `Grammar` is where rules are made. A rule is a pattern with a token type, and optionally two hooks:

```python
grammar.rule(pattern, Kind.X)                # matches become X tokens
grammar.rule(pattern, Kind.X, rank=5)        # with a rank, 0 by default
grammar.skip(pattern)                        # matches are consumed, no token
grammar.rerank(pattern, rank=2)              # change the rank of a pattern
grammar.drop(pattern)                        # remove the rule
```

Patterns are `str` or `bytes` sources, or compiled patterns from [`regex`](https://pypi.org/project/regex/), which adds
variable length lookbehind and more to `re`. All the rules of a grammar share one pattern type, fixed by the first one.
Flags are resolved, so equivalent patterns are the same rule. A grammar is also a mapping from `Regex` to
`(rule, rank)`, with `|` and `&` to combine grammars.

**Choosing between rules**, at each position:

1. The highest rank with any match wins.
2. Within that rank, the longest match wins.
3. On equal length, the rule added first wins.

So operators can be plain rules of one rank, and `**=` still beats `**`, which beats `*`.

## Hooks

A hook receives the tokenizer first, so it can consume input, look ahead or switch scopes.

**`on_match(tokenizer, match)`** decides what the match becomes. It returns a `Token` (made with
`tokenizer.mint(match, type)`), a member of the token enum to make the token with, `Skip` to drop the match, or `None`
for the type of the rule. A rule that has a type keeps it: its `on_match` can only return `None` or `Skip`, and a
token or an enum member raises `TypeError`.

**`on_token(tokenizer, token)`** runs once the token is made. It returns a replacement `Token`, an enum member to make
it with instead, `Skip` to drop it, or `None` to keep it. It never runs for a match `on_match` dropped.

Both are decorators too, take the type of the rule as an optional second argument, and return the hook unchanged,
so one hook can serve several patterns. Keywords are the classic case:

```python
KEYWORDS = {"if": Kind.IF, "else": Kind.ELSE}

@lexer.on_token(r"[A-Za-z_]\w*", Kind.NAME)
def keyword(tokenizer, token):
    return KEYWORDS.get(token.data)  # a keyword's type, or None to keep NAME
```

This lexes `if ifx else` as `IF NAME ELSE`. A rule for `if` with a higher rank would lex `ifx` as `IF` and `x`, since
the rank wins before the length does.

**Keep hooks repeatable.** A checkpoint can run a hook for tokens that are then thrown away, so anything a hook does
outside the tokenizer may happen more than once.

**Hooks must be importable to be pickled**: module level functions, or `functools.partial` of them. Lambdas and local
functions work until the first pickle.

## Scopes

The scope on top of the stack decides what matches. A hook enters one with `tokenizer.enter(lexicon)` and leaves it
with `tokenizer.leave()`, so a string has its own rules, and the quote that ends it takes the tokenizer back:

```python
def open_string(tokenizer, match):
    tokenizer.enter(STRING)

def close_string(tokenizer, match):
    tokenizer.leave()

from lexmod.rules.lexicogrammar import Grammar

string = Grammar[Kind, str]()
string.rule(r'"', Kind.QUOTE, on_match=close_string)
string.rule(r"\\.", Kind.ESCAPE)
string.rule(r'[^"\\]+', Kind.TEXT)
STRING = string.freeze()

lexer.rule(r'"', Kind.QUOTE, on_match=open_string)
```

```
NAME 'say' Cursor(row=1, col=1) Cursor(row=1, col=4)
OP '=' Cursor(row=1, col=5) Cursor(row=1, col=6)
QUOTE '"' Cursor(row=1, col=7) Cursor(row=1, col=8)
TEXT 'a' Cursor(row=1, col=8) Cursor(row=1, col=9)
ESCAPE '\\"' Cursor(row=1, col=9) Cursor(row=1, col=11)
TEXT 'b' Cursor(row=1, col=11) Cursor(row=1, col=12)
QUOTE '"' Cursor(row=1, col=12) Cursor(row=1, col=13)
```

for `say = "a\"b"`. `tokenizer.using(lexicon)` is the `with` form of the same, which leaves every scope it entered when
the block ends. A scope that must depend on state, such as the indentation widths of Python, can be a lexicon made for
that state: the state lives in which lexicon is on top, so the tokenizer needs none of its own.

`freeze()` turns a grammar into a read-only `Lexicon`, a snapshot that is safe to share between threads, and
`unfreeze()` turns it back into a grammar to edit.

## Malformed text

The `malformed` rules of a lexer are tried only where no rule of the scope matches. They describe the mistakes the user
is likely to make, so those become tokens you can report, instead of stopping at the first one:

```python
lexer.malformed.rule(r".", Kind.ERROR)
```

They never change how valid input lexes. Where neither kind of rule matches, iterating raises a `SyntaxError` with the
line, column and source line.

A lexer is not quite a grammar, because it carries its malformed rules along:

- `|`, `&`, `|=` and `&=` combine the malformed rules too, with the same operator, when the other side is a lexer. A
  plain lexicon has none, so it leaves the malformed rules of the lexer as they are.
- `==` compares the malformed rules as well, and a lexer is never equal to a plain `Lexicon` or `Grammar`.
- `freeze()` and `unfreeze()` give a plain `Lexicon` and `Grammar` without the malformed rules, which are frozen apart:
  `Tokenizer(src, lexer.freeze(), lexer.malformed.freeze())`.
- Copying and pickling keep the malformed rules.

## Looking ahead and copying

```python
tokens = lexer.tokenize(src)
with tokens.checkpoint():
    ahead = [next(tokens), next(tokens)]  # the tokenizer is back where it started after this
```

A tokenizer can also be copied (`copy.copy`, `copy.deepcopy`) or pickled at any token, with its scopes, and resumes
from there. `untokenize` joins tokens back into text.

## The Python tokenizer

`examples/python_tokenizer.py` tokenizes Python 3.15 and compares itself with `tokenize` token by token:

```
python examples/python_tokenizer.py
```

It runs the report. `main(src)` compares one source and shows where the tokens differ, if they do.

## Development

```
pip install -e ".[dev]"
pytest
```

## License

MIT, see [LICENSE](LICENSE).
