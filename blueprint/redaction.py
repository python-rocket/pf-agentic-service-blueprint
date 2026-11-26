"""Personal data never reaches a model in clear text.

Before a model call, known names and common patterns are replaced with placeholders like [CLIENT] or [EMAIL_1].
After the call, placeholders in the answer are put back. The production version adds an NER model
(Presidio with spaCy) for names the system does not know yet; this blueprint keeps the two layers that matter
most and are easy to test: known names and patterns.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class KnownName:
    value: str
    placeholder: str  # e.g. "[CLIENT]"


PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "PHONE": re.compile(r"(?<![\w-])(?:\+\d{1,3}[\s-]?|0)\d{2,4}[\s/-]?\d{3,}(?:[\s-]?\d{2,})?"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}\b"),
    "URL": re.compile(r"https?://\S+"),
}


@dataclass
class Redactor:
    known: list[KnownName] = field(default_factory=list)
    _restore: dict[str, str] = field(default_factory=dict)
    _counts: Counter = field(default_factory=Counter)

    def redact(self, text: str) -> str:
        # Patterns first, so a name inside an email address goes out with the whole address.
        for kind, pattern in PATTERNS.items():
            def repl(match: re.Match[str], kind: str = kind) -> str:
                existing = [k for k, v in self._restore.items() if v == match.group(0)]
                if existing:
                    return existing[0]
                self._counts[kind] += 1
                placeholder = f"[{kind}_{sum(1 for k in self._restore if k.startswith(f'[{kind}_')) + 1}]"
                self._restore[placeholder] = match.group(0)
                return placeholder
            text = pattern.sub(repl, text)
        # Longest names first, so "Anna Berger" wins over "Anna".
        for name in sorted(self.known, key=lambda n: len(n.value), reverse=True):
            pattern = re.compile(rf"\b{re.escape(name.value)}\b", re.IGNORECASE)
            text, n = pattern.subn(name.placeholder, text)
            if n:
                self._restore.setdefault(name.placeholder, name.value.split()[0])
                self._counts[name.placeholder] += n
        return text

    def restore(self, text: str) -> str:
        for placeholder, value in self._restore.items():
            text = text.replace(placeholder, value)
        return text

    def stats(self) -> dict[str, int]:
        return dict(self._counts)
