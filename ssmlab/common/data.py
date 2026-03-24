"""Synthetic subject-predicate-object data generation utilities."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


SUBJECTS = [
    "alice",
    "bob",
    "carol",
    "dave",
    "eve",
    "frank",
    "grace",
    "heidi",
    "ivy",
    "judy",
    "mallory",
    "nora",
    "oscar",
    "piper",
    "quinn",
    "riley",
    "sam",
    "trent",
    "victor",
    "wendy",
]

PREDICATES = [
    "likes",
    "builds",
    "drives",
    "teaches",
    "paints",
    "repairs",
    "reads",
    "writes",
    "supports",
    "studies",
    "carries",
    "orders",
    "watches",
    "measures",
    "moves",
    "tracks",
    "inspects",
    "calls",
    "tests",
    "greets",
]

OBJECTS = [
    "apple",
    "book",
    "car",
    "robot",
    "violin",
    "report",
    "bridge",
    "model",
    "letter",
    "package",
    "sensor",
    "engine",
    "garden",
    "puzzle",
    "map",
    "server",
    "dataset",
    "ticket",
    "house",
    "painting",
]

ADJECTIVES = [
    "blue",
    "small",
    "modern",
    "heavy",
    "quiet",
    "bright",
    "fast",
    "clean",
    "wooden",
    "smart",
]

ADVERBS = [
    "carefully",
    "quickly",
    "quietly",
    "happily",
    "eagerly",
    "calmly",
]

JOINERS = [" and ", ", and ", "; "]

# Keep parsing permissive so slightly messy generations can still be evaluated.
TRIPLE_RE = re.compile(r"\(\s*([a-z0-9\-']+)\s*,\s*([a-z0-9\-']+)\s*,\s*([a-z0-9\-']+)\s*\)")


@dataclass(frozen=True)
class Example:
    """One complete sample used for training, validation, or inference demos."""

    sentence: str
    prompt: str
    target: str
    triples: list[tuple[str, str, str]]


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace so training and parsing use the same format."""

    return re.sub(r"\s+", " ", text.strip().lower())


def build_prompt(sentence: str) -> str:
    """Wrap a sentence in the fixed instruction format used during training."""

    return f"extract: {normalize_text(sentence)} answer: "


def format_target(triples: list[tuple[str, str, str]]) -> str:
    """Render triples exactly as the model is expected to emit them."""

    items = [f"({subject}, {obj}, {predicate})" for subject, obj, predicate in triples]
    return "[" + ", ".join(items) + "]"


def parse_output(text: str) -> list[tuple[str, str, str]]:
    """Recover structured triples from the model's generated text."""

    normalized = normalize_text(text)
    return [match.groups() for match in TRIPLE_RE.finditer(normalized)]


def _article_for(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def _object_phrase(rng: random.Random, obj: str) -> str:
    """Add lightweight variation so the model sees more than bare noun phrases."""

    parts: list[str] = []
    roll = rng.random()
    if roll < 0.35:
        parts.append("the")
    elif roll < 0.5:
        parts.append(_article_for(obj))

    if rng.random() < 0.35:
        parts.append(rng.choice(ADJECTIVES))

    parts.append(obj)
    return " ".join(parts)


def _make_clause(rng: random.Random) -> tuple[str, tuple[str, str, str]]:
    """Build one clause and the SPO triple it should map to."""

    subject = rng.choice(SUBJECTS)
    predicate = rng.choice(PREDICATES)
    obj = rng.choice(OBJECTS)

    words = [subject]
    if rng.random() < 0.3:
        words.append(rng.choice(ADVERBS))
    words.append(predicate)
    words.append(_object_phrase(rng, obj))

    return " ".join(words), (subject, obj, predicate)


def generate_example(rng: random.Random) -> Example:
    """Sample a short multi-clause sentence and its expected triple list."""

    clause_count_roll = rng.random()
    if clause_count_roll < 0.55:
        clause_count = 1
    elif clause_count_roll < 0.9:
        clause_count = 2
    else:
        clause_count = 3

    clauses: list[str] = []
    triples: list[tuple[str, str, str]] = []
    used = set[tuple[str, str, str]]()

    while len(clauses) < clause_count:
        clause, triple = _make_clause(rng)
        # Avoid duplicate facts inside one sentence so the target list stays unambiguous.
        if triple in used:
            continue
        used.add(triple)
        clauses.append(clause)
        triples.append(triple)

    sentence = clauses[0]
    for clause in clauses[1:]:
        sentence += rng.choice(JOINERS) + clause
    sentence = normalize_text(sentence) + "."

    return Example(
        sentence=sentence,
        prompt=build_prompt(sentence),
        target=format_target(triples),
        triples=triples,
    )


def build_split(size: int, seed: int) -> list[Example]:
    """Create a deterministic dataset split from a fixed RNG seed."""

    rng = random.Random(seed)
    return [generate_example(rng) for _ in range(size)]


def build_splits(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 7,
) -> tuple[list[Example], list[Example], list[Example]]:
    """Use different seeds per split so evaluation examples are unseen but reproducible."""

    train_examples = build_split(train_size, seed)
    val_examples = build_split(val_size, seed + 1)
    test_examples = build_split(test_size, seed + 2)
    return train_examples, val_examples, test_examples
