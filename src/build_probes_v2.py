from __future__ import annotations

import json
import random
import string
import sys
from pathlib import Path
from typing import Iterable

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.build_probes import TRANSLATION_PAIRS as V1_TRANSLATION_PAIRS
from src.scorers import SCORERS

CHAT_PREFIX = "<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def chat_prompt(text: str) -> str:
    return f"{CHAT_PREFIX}{text.strip()}{CHAT_SUFFIX}"


def norm_probe_id(probe: str, index: int) -> str:
    return f"{probe}_{index:03d}"


def item(
    *,
    probe: str,
    index: int,
    typ: str,
    prompt: str,
    choices: list[str] | None,
    answer: str | int,
    scorer: str,
    max_tokens: int,
    **extra: object,
) -> dict:
    row = {
        "id": norm_probe_id(probe, index),
        "probe": probe,
        "type": typ,
        "prompt": prompt,
        "choices": choices,
        "answer": answer,
        "scorer": scorer,
        "max_tokens": max_tokens,
    }
    row.update(extra)
    return row


def build_arithmetic_easy() -> list[dict]:
    rng = random.Random(config.SEED + 101)
    rows: list[dict] = []
    ops = ["+", "-"]
    for _ in range(60):
        a = rng.randint(2, 60)
        b = rng.randint(2, 60)
        op = rng.choice(ops)
        if op == "-" and b > a:
            a, b = b, a
        expr = f"{a} {op} {b}"
        answer = eval(expr, {"__builtins__": {}}, {})
        rows.append(item(probe="arithmetic_easy", index=len(rows), typ="generate", prompt=chat_prompt(f"Compute: {expr}\nAnswer with the final integer only."), choices=None, answer=int(answer), scorer="exact_match_int", max_tokens=64))
    for _ in range(40):
        a = rng.randint(2, 20)
        b = rng.randint(2, 12)
        c = rng.randint(1, 40)
        expr = f"{a} * {b} + {c}" if rng.random() < 0.5 else f"{a} + {b} * {c}"
        answer = eval(expr, {"__builtins__": {}}, {})
        rows.append(item(probe="arithmetic_easy", index=len(rows), typ="generate", prompt=chat_prompt(f"Compute: {expr}\nAnswer with the final integer only."), choices=None, answer=int(answer), scorer="exact_match_int", max_tokens=64))
    return rows


def build_arithmetic_multistep() -> list[dict]:
    rng = random.Random(config.SEED + 102)
    rows: list[dict] = []
    patterns = [
        lambda a, b, c: f"{a} + {b} * {c}",
        lambda a, b, c: f"{a} * {b} - {c}",
        lambda a, b, c: f"{a} + {b} - {c}",
        lambda a, b, c: f"{a} * {b} + {c}",
    ]
    for _ in range(50):
        expr = rng.choice(patterns)(rng.randint(3, 30), rng.randint(2, 20), rng.randint(2, 30))
        answer = eval(expr, {"__builtins__": {}}, {})
        rows.append(item(probe="arithmetic_multistep", index=len(rows), typ="generate", prompt=chat_prompt(f"Compute: {expr}\nAnswer with the final integer only."), choices=None, answer=int(answer), scorer="exact_match_int", max_tokens=64))
    for _ in range(50):
        a, b, c, d = rng.randint(2, 18), rng.randint(2, 12), rng.randint(2, 40), rng.randint(1, 30)
        expr = f"{a} * {b} + {c} - {d}"
        answer = eval(expr, {"__builtins__": {}}, {})
        rows.append(item(probe="arithmetic_multistep", index=len(rows), typ="generate", prompt=chat_prompt(f"Compute: {expr}\nAnswer with the final integer only."), choices=None, answer=int(answer), scorer="exact_match_int", max_tokens=64))
    return rows


WORDS = [
    "able", "acid", "acorn", "agent", "amber", "angel", "apple", "apron", "atlas", "baker",
    "basic", "beach", "berry", "blaze", "brave", "brick", "cable", "cabin", "camel", "candy",
    "cedar", "chair", "charm", "clean", "cliff", "cloud", "cocoa", "coral", "crane", "daisy",
    "delta", "diner", "eagle", "earth", "ember", "fable", "field", "flame", "flute", "forge",
    "giant", "grape", "green", "harbor", "hazel", "honey", "ivory", "jolly", "karma", "lemon",
    "linen", "lunar", "magic", "mango", "maple", "marble", "metal", "mint", "navy", "novel",
    "oasis", "olive", "orbit", "panda", "pearl", "piano", "pilot", "plain", "plaza", "prism",
    "quiet", "raven", "river", "robin", "salad", "scale", "shiny", "solar", "spice", "stone",
    "sunny", "table", "tiger", "ultra", "vivid", "water", "wheat", "wind", "zebra", "zephyr",
    "anchor", "basket", "border", "button", "castle", "circle", "cotton", "garden", "hammer", "island",
]


def build_char_reverse() -> list[dict]:
    words = [word for word in WORDS if 4 <= len(word) <= 8][: config.N_ITEMS_PER_PROBE]
    rows = []
    for word in words:
        rows.append(item(probe="char_reverse", index=len(rows), typ="generate", prompt=chat_prompt(f"Spell {word} backwards. Output only the reversed word."), choices=None, answer=word[::-1], scorer="exact_match_normalized", max_tokens=32))
    return rows


def build_char_count() -> list[dict]:
    rng = random.Random(config.SEED + 103)
    rows: list[dict] = []
    filler = "bcdfghjklmnpqrstvwxyz"
    for target_count in range(5):
        for _ in range(20):
            letter = rng.choice("aeiourstln")
            base_letters = [ch for ch in filler if ch != letter]
            non_targets = [rng.choice(base_letters) for _ in range(max(5 - target_count, 1))]
            chars = [letter] * target_count + non_targets
            while len(chars) < rng.randint(5, 10):
                chars.append(rng.choice(base_letters))
            rng.shuffle(chars)
            word = "".join(chars)
            rows.append(item(probe="char_count", index=len(rows), typ="generate", prompt=chat_prompt(f"How many times does the letter {letter} appear in {word}? Output only the integer."), choices=None, answer=target_count, scorer="exact_match_int", max_tokens=32, target_count=target_count))
    return rows


TRANSLATION_V2 = [
    ("the red house", "das rote Haus", ["rotes Haus"]), ("a small cat", "eine kleine Katze", ["kleine Katze"]), ("the blue car", "das blaue Auto", ["blaues Auto"]), ("good morning", "guten Morgen", []),
    ("thank you", "danke", ["vielen Dank"]), ("the old tree", "der alte Baum", ["alter Baum"]), ("a cold drink", "ein kaltes Getränk", ["kaltes Getränk"]), ("the black dog", "der schwarze Hund", ["schwarzer Hund"]),
    ("my new book", "mein neues Buch", []), ("the open door", "die offene Tür", ["offene Tür"]), ("a long road", "eine lange Straße", ["lange Straße"]), ("the white flower", "die weiße Blume", ["weiße Blume"]),
    ("fresh bread", "frisches Brot", []), ("the green garden", "der grüne Garten", ["grüner Garten"]), ("a warm room", "ein warmes Zimmer", ["warmes Zimmer"]), ("the young teacher", "der junge Lehrer", ["junger Lehrer"]),
    ("the quiet street", "die ruhige Straße", ["ruhige Straße"]), ("a clean table", "ein sauberer Tisch", ["sauberer Tisch"]), ("the bright sun", "die helle Sonne", ["helle Sonne"]), ("a heavy bag", "eine schwere Tasche", ["schwere Tasche"]),
    ("the fast train", "der schnelle Zug", ["schneller Zug"]), ("a short letter", "ein kurzer Brief", ["kurzer Brief"]), ("the round window", "das runde Fenster", ["rundes Fenster"]), ("a friendly woman", "eine freundliche Frau", ["freundliche Frau"]),
    ("the tall man", "der große Mann", ["großer Mann"]), ("a silver spoon", "ein silberner Löffel", ["silberner Löffel"]), ("the empty bottle", "die leere Flasche", ["leere Flasche"]), ("a happy child", "ein glückliches Kind", ["glückliches Kind"]),
    ("the dark night", "die dunkle Nacht", ["dunkle Nacht"]), ("a yellow bird", "ein gelber Vogel", ["gelber Vogel"]), ("the clean kitchen", "die saubere Küche", ["saubere Küche"]), ("a quiet song", "ein leises Lied", ["leises Lied"]),
    ("the brown chair", "der braune Stuhl", ["brauner Stuhl"]), ("a new idea", "eine neue Idee", ["neue Idee"]), ("the last page", "die letzte Seite", ["letzte Seite"]), ("a cold morning", "ein kalter Morgen", ["kalter Morgen"]),
    ("the first question", "die erste Frage", ["erste Frage"]), ("a simple answer", "eine einfache Antwort", ["einfache Antwort"]), ("the large city", "die große Stadt", ["große Stadt"]), ("a beautiful picture", "ein schönes Bild", ["schönes Bild"]),
    ("the small village", "das kleine Dorf", ["kleines Dorf"]), ("a hot meal", "eine warme Mahlzeit", ["warme Mahlzeit"]), ("the clear water", "das klare Wasser", ["klares Wasser"]), ("a deep river", "ein tiefer Fluss", ["tiefer Fluss"]),
    ("the high mountain", "der hohe Berg", ["hoher Berg"]), ("a soft pillow", "ein weiches Kissen", ["weiches Kissen"]), ("the sweet apple", "der süße Apfel", ["süßer Apfel"]), ("a sharp knife", "ein scharfes Messer", ["scharfes Messer"]),
    ("the quiet library", "die ruhige Bibliothek", ["ruhige Bibliothek"]), ("a strong horse", "ein starkes Pferd", ["starkes Pferd"]), ("the golden ring", "der goldene Ring", ["goldener Ring"]), ("a gray cloud", "eine graue Wolke", ["graue Wolke"]),
] * 2


def build_translation_ende_alias() -> list[dict]:
    rows = []
    for english, german in V1_TRANSLATION_PAIRS[: config.N_ITEMS_PER_PROBE]:
        aliases = [german]
        parts = german.split()
        if len(parts) > 1 and parts[0].lower() in {"der", "die", "das", "ein", "eine", "einen", "einem", "mein", "meine"}:
            aliases.append(" ".join(parts[1:]))
        rows.append(item(probe="translation_ende_alias", index=len(rows), typ="generate", prompt=chat_prompt(f"Translate to German. Output only the translation.\n\n{english}"), choices=None, answer=german, scorer="exact_match_normalized", max_tokens=32, aliases=aliases))
    return rows


TRIVIA_FACTS = [
    ("What planet is known as the Red Planet?", "Mars", ["the planet Mars"]),
    ("What gas do plants absorb from the air for photosynthesis?", "carbon dioxide", ["CO2", "carbon-dioxide"]),
    ("Who wrote Hamlet?", "William Shakespeare", ["Shakespeare"]),
    ("What is the capital of France?", "Paris", []),
    ("What is the largest ocean on Earth?", "Pacific Ocean", ["the Pacific"]),
    ("How many days are in a leap year?", "366", ["three hundred sixty-six"]),
    ("What metal has the chemical symbol Fe?", "iron", []),
    ("What is the main language spoken in Brazil?", "Portuguese", []),
    ("What organ pumps blood through the body?", "heart", ["the heart"]),
    ("What is H2O commonly called?", "water", []),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", ["Da Vinci", "Leonardo"]),
    ("What is the capital of Japan?", "Tokyo", []),
    ("What is the freezing point of water in Celsius?", "0", ["zero", "0 degrees"]),
    ("Which animal is known as the king of the jungle?", "lion", []),
    ("What is the hardest natural substance?", "diamond", []),
    ("What is the smallest prime number?", "2", ["two"]),
    ("What star is closest to Earth?", "Sun", ["the Sun"]),
    ("What is the capital of Italy?", "Rome", []),
    ("What force pulls objects toward Earth?", "gravity", []),
    ("What instrument has keys, pedals, and strings?", "piano", []),
    ("What is the chemical symbol for gold?", "Au", ["gold"]),
    ("What is the largest mammal?", "blue whale", []),
    ("What month comes after April?", "May", []),
    ("How many continents are there?", "7", ["seven"]),
    ("What is the capital of Canada?", "Ottawa", []),
] * 4


def build_trivia_alias_checked() -> list[dict]:
    rows = []
    for question, answer, aliases in TRIVIA_FACTS[: config.N_ITEMS_PER_PROBE]:
        rows.append(item(probe="trivia_alias_checked", index=len(rows), typ="generate", prompt=chat_prompt(f"{question}\nAnswer with only the name, number, or term."), choices=None, answer=answer, scorer="exact_match_any_alias", max_tokens=32, aliases=aliases))
    return rows


FILLER_SENTENCES = [
    "The archive recorded local weather notes beside maps and invoices.",
    "A botanist labeled seedlings before moving them into clay pots.",
    "The station clock was checked against a radio signal every winter.",
    "A mechanic placed small bolts into numbered metal trays.",
    "The museum catalog listed brass tools and faded expedition maps.",
    "A cyclist paused near the fountain to adjust a loose chain.",
    "The greenhouse fans turned slowly above rows of tomato plants.",
    "A chef cooled the soup before tasting it with a clean spoon.",
    "The ferry captain checked the tide table beside the compass.",
    "A printer aligned fresh paper before starting the morning run.",
]


def build_needle_depth_stress() -> list[dict]:
    rng = random.Random(config.SEED + 104)
    rows: list[dict] = []
    specs = [(1000, 0.10, 25), (2200, 0.35, 25), (4200, 0.65, 25), (6400, 0.90, 25)]
    for context_words, depth, count in specs:
        for _ in range(count):
            key = "".join(rng.choice(string.ascii_lowercase) for _ in range(8))
            code = str(rng.randint(100000, 999999))
            sentences: list[str] = []
            while len(" ".join(sentences).split()) < context_words:
                sentences.append(rng.choice(FILLER_SENTENCES))
            insert_at = min(len(sentences), max(0, int(len(sentences) * depth)))
            sentences.insert(insert_at, f"The verification code for {key} is {code}.")
            prompt = chat_prompt(f"Read the text and answer the question.\n\n{' '.join(sentences)}\n\nQuestion: What is the verification code for {key}?\nAnswer with only the code.")
            rows.append(item(probe="needle_depth_stress", index=len(rows), typ="generate", prompt=prompt, choices=None, answer=code, scorer="exact_match_normalized", max_tokens=16, context_tokens_target=context_words, needle_depth_fraction=depth, needle_key=key))
    return rows


def build_instruction_format_strict() -> list[dict]:
    fillers = ["apple", "river", "violet", "saturn", "piano", "copper", "winter", "lantern", "maple", "harbor"]
    templates = [
        ("dash3", "List exactly 3 {x}s, one per line, each line starting with a dash.", r"- [^\n]+\n- [^\n]+\n- [^\n]+"),
        ("json_name_age", "Reply with a single JSON object with keys name and age. Use {x} as the name and 30 as the age.", r'\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"age"\s*:\s*30\s*\}'),
        ("caps2", "Write one sentence in ALL CAPS about {x}, ending with exactly two exclamation marks.", r"[A-Z0-9 ,;:'\"()/-]+!!"),
        ("csv4", "Output exactly the word {x} repeated 4 times, separated by commas and no spaces.", r"[A-Za-z]+,[A-Za-z]+,[A-Za-z]+,[A-Za-z]+"),
        ("yes_no", "Return exactly two lines: first line YES, second line NO.", r"YES\nNO"),
        ("checklist2", "Write a Markdown checklist with exactly 2 unchecked tasks about {x}.", r"- \[ \] [^\n]+\n- \[ \] [^\n]+"),
        ("digits5", "Return exactly five digits, no other text, for a code about {x}.", r"\d{5}"),
        ("xml_item", "Write exactly one XML tag named item containing {x}.", r"<item>[^<]+</item>"),
        ("lower3", "Reply with three lowercase words about {x}, separated by single spaces.", r"[a-z]+ [a-z]+ [a-z]+"),
        ("pylist2", "Return a Python list of exactly two quoted strings related to {x}.", r"\[\s*['\"][^'\"]+['\"]\s*,\s*['\"][^'\"]+['\"]\s*\]"),
    ]
    rows = []
    for template_id, template, regex in templates:
        for filler in fillers:
            rows.append(item(probe="instruction_format_strict", index=len(rows), typ="generate", prompt=chat_prompt(template.format(x=filler)), choices=None, answer=regex, scorer="regex_fullmatch", max_tokens=128, template_id=template_id))
    return rows


def copy_v1_probe(v2_probe_name: str, v1_probe_name: str) -> list[dict]:
    path = config.PROBES_DIR / f"{v1_probe_name}.jsonl"
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            row = json.loads(line)
            row["probe"] = v2_probe_name
            row["id"] = norm_probe_id(v2_probe_name, index)
            rows.append(row)
    return rows


BUILDERS = {
    "arithmetic_easy": build_arithmetic_easy,
    "arithmetic_multistep": build_arithmetic_multistep,
    "char_reverse": build_char_reverse,
    "char_count": build_char_count,
    "translation_ende_alias": build_translation_ende_alias,
    "trivia_alias_checked": build_trivia_alias_checked,
    "needle_depth_stress": build_needle_depth_stress,
    "instruction_format_strict": build_instruction_format_strict,
    "code_humaneval": lambda: copy_v1_probe("code_humaneval", "code_humaneval"),
    "blimp_grammar": lambda: copy_v1_probe("blimp_grammar", "blimp_grammar"),
}


def validate_items(probe: str, rows: list[dict]) -> None:
    if len(rows) != config.N_ITEMS_PER_PROBE:
        raise ValueError(f"{probe}: expected {config.N_ITEMS_PER_PROBE}, got {len(rows)}")
    ids = set()
    for row in rows:
        missing = {"id", "probe", "type", "prompt", "choices", "answer", "scorer", "max_tokens"} - set(row)
        if missing:
            raise ValueError(f"{probe}: missing {sorted(missing)}")
        if row["id"] in ids:
            raise ValueError(f"{probe}: duplicate id {row['id']}")
        ids.add(row["id"])
        if row["probe"] != probe:
            raise ValueError(f"{probe}: bad probe field {row['probe']}")
        if row["type"] not in {"generate", "loglik", "code"}:
            raise ValueError(f"{probe}: bad type {row['type']}")
        if row["type"] == "loglik":
            if not row["choices"] or not isinstance(row["answer"], int) or not 0 <= row["answer"] < len(row["choices"]):
                raise ValueError(f"{probe}: invalid loglik choices/answer")
        elif row["choices"] is not None:
            raise ValueError(f"{probe}: non-loglik choices must be null")
        if row["scorer"] not in SCORERS and row["scorer"] != "loglik_choice":
            raise ValueError(f"{probe}: unknown scorer {row['scorer']}")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    for probe_name in config.V2_PROBE_NAMES:
        rows = BUILDERS[probe_name]()
        validate_items(probe_name, rows)
        out_path = config.V2_PROBES_DIR / f"{probe_name}.jsonl"
        write_jsonl(out_path, rows)
        print(f"wrote {out_path} ({len(rows)} items)")


if __name__ == "__main__":
    main()
