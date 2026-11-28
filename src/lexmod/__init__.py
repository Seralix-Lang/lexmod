"""
lexmod
~~~~~~

Modal lexing for Python 3.15 and newer.

Build a grammar of regular expressions, and read a source with a tokenizer whose scopes change what matches: inside a
string, a bracket, an indented block. A rule's hook can enter a scope and leave it again, a tokenizer can be stopped,
pickled and copied at any token, and the lexicons it reads with can be shared between threads.

:class:`Grammar` is where the rules are made, :class:`Lexer` is a grammar that also has rules for malformed text, and
:class:`Tokenizer` reads a source with either of them and iterates over :class:`Token` objects.
"""
from .rules import Grammar, Lexer, Lexicon, Null, Rule, RuleSpec, Skip
from .rx import Regex
from .stream import Cursor, Token, Tokenizer, untokenize

__all__ = (
    "Cursor",
    "Grammar",
    "Lexer",
    "Lexicon",
    "Null",
    "Regex",
    "Rule",
    "RuleSpec",
    "Skip",
    "Token",
    "Tokenizer",
    "untokenize",
)
