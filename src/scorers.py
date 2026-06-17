from __future__ import annotations

import re
import string
from typing import Callable

from src import sandbox_exec


def normalize_text(text: object) -> str:
    value = str(text).lower().strip()
    value = value.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", value).strip()


def _aliases(item: dict) -> list[str]:
    aliases = item.get("aliases") or []
    answer = item.get("answer")
    values: list[str] = []
    if answer is not None:
        values.append(str(answer))
    values.extend(str(alias) for alias in aliases)
    return values


def exact_match_int(response: str, item: dict) -> bool:
    matches = re.findall(r"[-+]?\d+", response.strip())
    if not matches:
        return False
    try:
        return int(matches[-1]) == int(item["answer"])
    except (TypeError, ValueError):
        return False


def exact_match_normalized(response: str, item: dict) -> bool:
    got = normalize_text(response)
    return got in {normalize_text(alias) for alias in _aliases(item)}


def exact_match_any_alias(response: str, item: dict) -> bool:
    return exact_match_normalized(response, item)


def regex_fullmatch(response: str, item: dict) -> bool:
    return re.fullmatch(str(item["answer"]), response.strip(), re.DOTALL) is not None


def humaneval_pass1(response: str, item: dict) -> bool:
    return sandbox_exec.run_humaneval(response, item["exec_payload"])


SCORERS: dict[str, Callable[[str, dict], bool]] = {
    "exact_match_int": exact_match_int,
    "exact_match_normalized": exact_match_normalized,
    "exact_match_any_alias": exact_match_any_alias,
    "regex_fullmatch": regex_fullmatch,
    "humaneval_pass1": humaneval_pass1,
}
