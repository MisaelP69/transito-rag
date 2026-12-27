"""Shared helpers: the question set, the dev/test split and confidence intervals."""
import csv
import math
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class Question:
    id: str
    type: str
    question: str
    evidence: set[str]  # any of these articles (or "131-D.2" style infractions) is correct
    fact: str  # regex on normalised text
    wrong: str = ""  # regex for a known misreading

    @property
    def split(self) -> str:
        """Odd ids are for development, even ids are held out."""
        return "dev" if int(self.id[1:]) % 2 else "test"

    def supported_by(self, chunk) -> bool:
        return chunk.article in self.evidence or chunk.id.removeprefix("art-") in self.evidence


def load_questions(split: str = "all") -> list[Question]:
    with open(HERE / "questions.csv", encoding="utf-8") as f:
        rows = [Question(r["id"], r["type"], r["question"], set(filter(None, r["evidence"].split("|"))), r["fact"], r["wrong"])
                for r in csv.DictReader(f)]
    return [q for q in rows if split in ("all", q.split)]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval: honest about how little 18 questions can tell us."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (centre - half) / (1 + z * z / n)), min(1.0, (centre + half) / (1 + z * z / n)))


def rate(flags: list[bool]) -> str:
    n, s = len(flags), sum(flags)
    if not n:
        return "n/a"
    low, high = wilson(s, n)
    return f"{s}/{n} = {s / n:.0%} [{low:.0%}, {high:.0%}]"
