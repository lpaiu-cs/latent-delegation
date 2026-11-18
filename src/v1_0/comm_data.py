"""RACE-style reading examples as (sender ids, receiver ids, Q-span, gold) for v1.0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.models.backbone_loader import DebugTokenizer
from src.utils.io import ExperimentConfig
from src.v0_9.task_scoring import _encode_text, sample_indices


LETTERS = "ABCD"
DEBUG_ANSWER_TOKEN_IDS = [4, 5, 6, 7]

SYNTHETIC_ROWS: list[dict[str, Any]] = [
    {
        "example_id": "synthetic_a.txt",
        "article": "Tom has a red bike . He rides it to school every morning with his sister Ann .",
        "question": "What color is the bike ?",
        "options": ["red", "blue", "green", "black"],
        "answer": "A",
    },
    {
        "example_id": "synthetic_a.txt",
        "article": "Tom has a red bike . He rides it to school every morning with his sister Ann .",
        "question": "Who rides to school with Tom every morning when the weather is good ?",
        "options": ["his father", "his sister Ann", "a friend", "nobody"],
        "answer": "B",
    },
    {
        "example_id": "synthetic_b.txt",
        "article": "The library opens at nine . Mary reads books about birds there on Sundays .",
        "question": "When does the library open ?",
        "options": ["at seven", "at eight", "at nine", "at ten"],
        "answer": "C",
    },
    {
        "example_id": "synthetic_b.txt",
        "article": "The library opens at nine . Mary reads books about birds there on Sundays .",
        "question": "What does Mary read about ?",
        "options": ["cars", "food", "music", "birds"],
        "answer": "D",
    },
    {
        "example_id": "synthetic_c.txt",
        "article": "A small cat lives in the old house near the river . It sleeps all day .",
        "question": "Where is the old house that the small cat lives in located ?",
        "options": ["near the river", "in the city", "on a hill", "by the sea"],
        "answer": "A",
    },
    {
        "example_id": "synthetic_c.txt",
        "article": "A small cat lives in the old house near the river . It sleeps all day .",
        "question": "What does the cat do ?",
        "options": ["runs", "sleeps", "eats", "sings"],
        "answer": "B",
    },
    {
        "example_id": "synthetic_d.txt",
        "article": "Sam plants trees in the park . The trees grow fast in spring .",
        "question": "Where does Sam plant trees ?",
        "options": ["in the park", "at school", "at home", "on a farm"],
        "answer": "A",
    },
    {
        "example_id": "synthetic_d.txt",
        "article": "Sam plants trees in the park . The trees grow fast in spring .",
        "question": "When do the trees grow fast ?",
        "options": ["in winter", "in spring", "in autumn", "at night"],
        "answer": "B",
    },
]


@dataclass(frozen=True)
class CommExample:
    """One reading example encoded for the sender (passage + question) and receiver (question only)."""

    example_id: str
    article_id: str
    sender_ids: list[int]
    receiver_ids: list[int]
    q_len: int
    gold_index: int
    note_ids: list[int]


def _encode_piece(tokenizer: Any, text: str) -> list[int]:
    ids = _encode_text(tokenizer, text)
    if isinstance(tokenizer, DebugTokenizer):
        # DebugTokenizer ignores add_special_tokens and always wraps with BOS/EOS.
        ids = ids[1:-1]
    return ids


def answer_token_ids(tokenizer: Any) -> list[int]:
    """Return the token ids of " A".." D"; raise if any letter is not a single token."""

    if isinstance(tokenizer, DebugTokenizer):
        return list(DEBUG_ANSWER_TOKEN_IDS)
    token_ids: list[int] = []
    for letter in LETTERS:
        ids = _encode_text(tokenizer, f" {letter}")
        if len(ids) != 1:
            raise ValueError(f"Answer letter ' {letter}' is not a single token: {ids}")
        token_ids.append(ids[0])
    return token_ids


def encode_example(tokenizer: Any, row: dict[str, Any], row_id: str) -> CommExample:
    """Encode one RACE row by concatenating separately encoded token pieces."""

    a, b, c, d = row["options"]
    context_ids = _encode_piece(tokenizer, f"Passage:\n{row['article']}\n\n")
    q_ids = _encode_piece(tokenizer, f"Question: {row['question']}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:")
    bos = [tokenizer.bos_token_id]
    note_ids = (
        bos
        + context_ids
        + _encode_piece(tokenizer, f"Question: {row['question']}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n")
        + _encode_piece(tokenizer, 'The sentence in the passage that answers the question is: "')
    )
    return CommExample(
        example_id=row_id,
        article_id=str(row["example_id"]),
        sender_ids=bos + context_ids + q_ids,
        receiver_ids=bos + q_ids,
        q_len=len(q_ids),
        gold_index=LETTERS.index(row["answer"]),
        note_ids=note_ids,
    )


def hinted_receiver_ids(tokenizer: Any, example: CommExample, hint: str) -> list[int]:
    """Receiver ids with a text hint before the question: BOS + ids(hint) + question-part ids."""

    return [tokenizer.bos_token_id] + _encode_piece(tokenizer, hint) + example.receiver_ids[1:]


def passage_slot(example: CommExample) -> slice:
    """Positions 1..P of the passage prefix ("Passage:\\n…\\n\\n") in the sender ids (after BOS)."""

    return slice(1, len(example.sender_ids) - example.q_len)


def wide_receiver_ids(example: CommExample, filler_id: int) -> list[int]:
    """Wide-channel receiver ids: BOS + filler × P + question part, aligned 1:1 with `example.sender_ids`."""

    slot = passage_slot(example)
    return example.sender_ids[:1] + [filler_id] * (slot.stop - slot.start) + example.sender_ids[slot.stop :]


def build_comm_examples(
    config: ExperimentConfig,
    tokenizer: Any,
    split_key: str,
    sample_count: int | None = None,
) -> tuple[list[CommExample], dict[str, Any], list[dict[str, Any]]]:
    """Sample a split ("train" | "dev" | "test" | "fresh"), keeping the first rows within the sender length budget.

    `sample_count` overrides the split's count; the seeded walk is the same, so smaller counts are prefixes.
    A spec `{continues: <split>}` walks that split's seeded permutation, skips its first `sample_count`
    length-passing rows (that split's examples) and keeps all the rest, so the two never overlap.
    """

    comm = config.raw["comm"]
    spec = dict(comm[split_key])
    skip = 0
    if "continues" in spec:
        base = comm[spec["continues"]]
        skip = int(base["sample_count"])
        spec = {"split": base["split"], "sampling_seed": base["sampling_seed"], "sample_count": None, **spec}
    if sample_count is not None:
        spec["sample_count"] = sample_count
    if config.data.use_synthetic_data:
        rows: Any = SYNTHETIC_ROWS
        dataset_name = "synthetic"
    else:
        from datasets import load_dataset

        rows = load_dataset(comm["dataset_name"], comm["dataset_config_name"], split=spec["split"])
        dataset_name = comm["dataset_name"]

    examples: list[CommExample] = []
    sample_metadata: list[dict[str, Any]] = []
    skipped_for_length = 0
    passed = 0  # length-passing rows seen, including the `skip` rows of a continued split
    for dataset_index in sample_indices(len(rows), len(rows), spec["sampling_seed"]):
        if spec["sample_count"] is not None and len(examples) >= spec["sample_count"]:
            break
        example = encode_example(tokenizer, rows[dataset_index], f"{spec['split']}:{dataset_index}")
        if len(example.sender_ids) > comm["max_sender_tokens"]:
            skipped_for_length += int(passed >= skip)
            continue
        passed += 1
        if passed <= skip:
            continue
        examples.append(example)
        sample_metadata.append(
            {
                "example_id": example.example_id,
                "article_id": example.article_id,
                "dataset_index": dataset_index,
                "sender_len": len(example.sender_ids),
                "q_len": example.q_len,
            }
        )
    slice_definition = {
        "dataset_name": dataset_name,
        "dataset_config_name": comm.get("dataset_config_name"),
        "split": spec["split"],
        "sample_count_requested": spec["sample_count"],
        "sample_count_actual": len(examples),
        "sampling_seed": spec["sampling_seed"],
        "max_sender_tokens": comm["max_sender_tokens"],
        "skipped_for_length": skipped_for_length,
        **({"continues": spec["continues"], "skipped_leading_examples": skip} if skip else {}),
    }
    return examples, slice_definition, sample_metadata
