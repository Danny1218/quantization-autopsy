from __future__ import annotations

import json
import random
import re
import string
from pathlib import Path
from typing import Iterable

from datasets import load_dataset

from src import config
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
    out = {
        "id": norm_probe_id(probe, index),
        "probe": probe,
        "type": typ,
        "prompt": prompt,
        "choices": choices,
        "answer": answer,
        "scorer": scorer,
        "max_tokens": max_tokens,
    }
    out.update(extra)
    return out


def answer_leq_words(answer: object, max_words: int = 4) -> bool:
    return len(str(answer).strip().split()) <= max_words


def build_arithmetic() -> list[dict]:
    """Generate 100 multi-step integer arithmetic word-free problems: 34 two-step, 33 three-step, 33 four-step, operands 2-99, ops +,-,*; prompt asks for the final integer only; scorer=`exact_match_int`, max_tokens=64."""
    rng = random.Random(config.SEED)
    counts = [(2, 34), (3, 33), (4, 33)]
    rows: list[dict] = []
    ops = ["+", "-", "*"]
    for steps, count in counts:
        for _ in range(count):
            operands = [rng.randint(2, 99) for _ in range(steps + 1)]
            chosen_ops = [rng.choice(ops) for _ in range(steps)]
            expr_parts = [str(operands[0])]
            for op, operand in zip(chosen_ops, operands[1:]):
                expr_parts.extend([op, str(operand)])
            expr = " ".join(expr_parts)
            answer = eval(expr, {"__builtins__": {}}, {})
            prompt = chat_prompt(f"Compute: {expr}\nAnswer with the final integer only.")
            rows.append(item(probe="arithmetic", index=len(rows), typ="generate", prompt=prompt, choices=None, answer=int(answer), scorer="exact_match_int", max_tokens=64))
    return rows


def build_trivia_recall() -> list[dict]:
    """Take the first 100 items of `datasets.load_dataset('mandarjoshi/trivia_qa','rc.nocontext',split='validation')` with answers <= 4 words; prompt = question + 'Answer with only the name/term.'; scorer=`exact_match_any_alias` (uses the dataset's `answer.aliases`, normalized lowercase/strip punctuation), max_tokens=32."""
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rows: list[dict] = []
    for row in ds:
        answer = row["answer"]["value"]
        if not answer_leq_words(answer):
            continue
        aliases = [a for a in row["answer"].get("aliases", []) if answer_leq_words(a)]
        prompt = chat_prompt(f"{row['question']}\nAnswer with only the name/term.")
        rows.append(item(probe="trivia_recall", index=len(rows), typ="generate", prompt=prompt, choices=None, answer=answer, scorer="exact_match_any_alias", max_tokens=32, aliases=aliases))
        if len(rows) == config.N_ITEMS_PER_PROBE:
            break
    return rows


def build_multihop() -> list[dict]:
    """Take the first 100 items of `datasets.load_dataset('hotpotqa/hotpot_qa','distractor',split='validation')` with answers <= 4 words; include the 10 context paragraphs in the prompt; scorer=`exact_match_normalized`, max_tokens=32."""
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rows: list[dict] = []
    for row in ds:
        if not answer_leq_words(row["answer"]):
            continue
        paragraphs = []
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
            paragraphs.append(f"{title}: {' '.join(sentences)}")
        context = "\n\n".join(paragraphs[:10])
        prompt = chat_prompt(f"Use the context to answer the question.\n\nContext:\n{context}\n\nQuestion: {row['question']}\nAnswer with only the answer.")
        rows.append(item(probe="multihop", index=len(rows), typ="generate", prompt=prompt, choices=None, answer=row["answer"], scorer="exact_match_normalized", max_tokens=32))
        if len(rows) == config.N_ITEMS_PER_PROBE:
            break
    return rows


def build_code_humaneval() -> list[dict]:
    """Take the first 100 of the 164 problems in `datasets.load_dataset('openai/openai_humaneval',split='test')`; prompt = the function signature+docstring with instruction 'Complete this function. Output only code.'; store the dataset's `test` and `entry_point` fields inside the item under key `exec_payload`; type='code', scorer=`humaneval_pass1`, max_tokens=512."""
    ds = load_dataset("openai/openai_humaneval", split="test")
    rows: list[dict] = []
    for row in ds.select(range(config.N_ITEMS_PER_PROBE)):
        prompt_text = f"{row['prompt'].rstrip()}\n\nComplete this function. Output only code."
        exec_payload = {"prompt": row["prompt"], "test": row["test"], "entry_point": row["entry_point"]}
        rows.append(item(probe="code_humaneval", index=len(rows), typ="code", prompt=chat_prompt(prompt_text), choices=None, answer="", scorer="humaneval_pass1", max_tokens=512, exec_payload=exec_payload))
    return rows


def build_instruction_format() -> list[dict]:
    """Generate 100 format-compliance tasks from 10 templates x 10 fillers, e.g. 'List exactly 3 fruits, one per line, each line starting with a dash', 'Reply with a single JSON object with keys name and age', 'Write one sentence in ALL CAPS ending with exactly two exclamation marks'; each item stores a verification regex in `answer`; scorer=`regex_fullmatch`, max_tokens=128."""
    fillers = ["apple", "river", "violet", "saturn", "piano", "copper", "winter", "lantern", "maple", "harbor"]
    templates = [
        ("List exactly 3 {x}s, one per line, each line starting with a dash.", r"- [^\n]+\n- [^\n]+\n- [^\n]+"),
        ("Reply with a single JSON object with keys name and age. Use {x} as the name and 30 as the age.", r'\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"age"\s*:\s*30\s*\}'),
        ("Write one sentence in ALL CAPS about {x}, ending with exactly two exclamation marks.", r"[A-Z0-9 ,;:'\"()/-]+!!"),
        ("Output exactly the word {x} repeated 4 times, separated by commas and no spaces.", r"[A-Za-z]+,[A-Za-z]+,[A-Za-z]+,[A-Za-z]+"),
        ("Return exactly two lines: first line YES, second line NO.", r"YES\nNO"),
        ("Write a Markdown checklist with exactly 2 unchecked tasks about {x}.", r"- \[ \] [^\n]+\n- \[ \] [^\n]+"),
        ("Return exactly five digits, no other text, for a code about {x}.", r"\d{5}"),
        ("Write exactly one XML tag named item containing {x}.", r"<item>[^<]+</item>"),
        ("Reply with three lowercase words about {x}, separated by single spaces.", r"[a-z]+ [a-z]+ [a-z]+"),
        ("Return a Python list of exactly two quoted strings related to {x}.", r"\[\s*['\"][^'\"]+['\"]\s*,\s*['\"][^'\"]+['\"]\s*\]"),
    ]
    rows: list[dict] = []
    for template, regex in templates:
        for filler in fillers:
            rows.append(item(probe="instruction_format", index=len(rows), typ="generate", prompt=chat_prompt(template.format(x=filler)), choices=None, answer=regex, scorer="regex_fullmatch", max_tokens=128))
    return rows


def parse_bbh_options(prompt: str) -> tuple[str, list[str]]:
    matches = list(re.finditer(r"\(([A-Z])\)\s*([^\n]+)", prompt))
    if not matches:
        raise ValueError("no BBH options found")
    stem = prompt[: matches[0].start()].rstrip() + "\nAnswer:"
    options = [f" ({m.group(1)}) {m.group(2).strip()}" for m in matches]
    return stem, options


def target_to_index(target: object) -> int:
    match = re.search(r"[A-Z]", str(target))
    if not match:
        raise ValueError(f"cannot parse target {target!r}")
    return ord(match.group(0)) - ord("A")


def build_logical_deduction() -> list[dict]:
    """Take 100 items split across `datasets.load_dataset('lukaemon/bbh','logical_deduction_three_objects',split='test')` (34), `...five_objects` (33), `...seven_objects` (33); type='loglik'; choices = the multiple-choice options appended to the question text; answer = correct index."""
    rows: list[dict] = []
    specs = [("logical_deduction_three_objects", 34), ("logical_deduction_five_objects", 33), ("logical_deduction_seven_objects", 33)]
    for cfg, count in specs:
        ds = load_dataset("lukaemon/bbh", cfg, split="test")
        for row in ds.select(range(count)):
            stem, choices = parse_bbh_options(row["input"])
            rows.append(item(probe="logical_deduction", index=len(rows), typ="loglik", prompt=stem, choices=choices, answer=target_to_index(row["target"]), scorer="loglik_choice", max_tokens=0))
    return rows


def build_winogrande() -> list[dict]:
    """First 100 of `datasets.load_dataset('allenai/winogrande','winogrande_xl',split='validation')`; type='loglik'; for each, the two choices are the full sentence with the blank filled by option1/option2."""
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    rows: list[dict] = []
    for row in ds.select(range(config.N_ITEMS_PER_PROBE)):
        stem = "Choose the more coherent sentence:"
        choices = [f" {row['sentence'].replace('_', row['option1'])}", f" {row['sentence'].replace('_', row['option2'])}"]
        rows.append(item(probe="winogrande", index=len(rows), typ="loglik", prompt=stem, choices=choices, answer=int(row["answer"]) - 1, scorer="loglik_choice", max_tokens=0))
    return rows


def build_blimp_grammar() -> list[dict]:
    """20 items each from 5 BLiMP configs of `nyu-mll/blimp`: `anaphor_number_agreement`, `determiner_noun_agreement_1`, `irregular_past_participle_verbs`, `principle_A_case_1`, `wh_questions_object_gap` (split='train'); type='loglik'; choices=[sentence_good, sentence_bad], answer=0; full-sentence log-prob comparison, length-normalized."""
    configs = [
        "anaphor_number_agreement",
        "determiner_noun_agreement_1",
        "irregular_past_participle_verbs",
        "principle_A_case_1",
        "wh_questions_object_gap",
    ]
    rows: list[dict] = []
    for cfg in configs:
        ds = load_dataset("nyu-mll/blimp", cfg, split="train")
        for row in ds.select(range(20)):
            rows.append(item(probe="blimp_grammar", index=len(rows), typ="loglik", prompt="", choices=[f" {row['sentence_good']}", f" {row['sentence_bad']}"], answer=0, scorer="loglik_choice", max_tokens=0))
    return rows


FILLER_SENTENCES = [
    "A quiet archive recorded weather notes from several coastal towns.",
    "The museum catalog listed brass tools beside faded expedition maps.",
    "During the afternoon, a clerk sorted receipts by month and color.",
    "A narrow bridge crossed the canal behind the old post office.",
    "Researchers compared mineral samples under a lamp with a blue shade.",
    "The bakery window displayed rolls, rye loaves, and small lemon cakes.",
    "Every winter the station clock was checked against a radio signal.",
    "A gardener labeled seedlings before moving them into clay pots.",
    "The ship manifest included fabric, lantern oil, rope, and tea.",
    "Several students copied the diagram into notebooks after the lecture.",
    "An engineer tightened the valve and wrote the pressure in a log.",
    "The librarian repaired a torn index card with transparent tape.",
    "A cyclist paused near the fountain to adjust a loose chain.",
    "The workshop smelled of cedar dust, warm metal, and machine oil.",
    "A field notebook described birds seen between sunrise and noon.",
    "The orchestra rehearsed a slow passage until the rhythm settled.",
    "A farmer counted crates before the truck left the loading bay.",
    "The observatory dome rotated slowly under a cloudless evening sky.",
    "A painter mixed green pigment on a square glass palette.",
    "The ferry captain checked the tide table beside the compass.",
    "A tailor measured dark wool for a coat with deep pockets.",
    "The recipe card called for barley, onions, pepper, and thyme.",
    "A mechanic placed labeled bolts into separate metal trays.",
    "The classroom map showed mountain ranges, rivers, and border lines.",
    "A small theatre hosted readings every Thursday during spring.",
    "The survey team marked each corner with a wooden stake.",
    "A jeweler inspected the clasp through a round magnifying lens.",
    "The printer aligned fresh paper before starting the morning run.",
    "A doctor folded the chart and returned it to the cabinet.",
    "The hiking guide described a ridge above the northern lake.",
    "An old radio played news while rain tapped the window.",
    "The warehouse lights hummed above rows of numbered shelves.",
    "A chef cooled the soup before tasting it with a clean spoon.",
    "The botanist pressed a leaf between sheets of plain paper.",
    "A train ticket was tucked inside the blue passport cover.",
    "The chess club stored boards in a cabinet near the stairs.",
    "A composer wrote eight bars, erased two, and started again.",
    "The quarry road curved past a stand of silver birch trees.",
    "A watchmaker arranged tiny gears on a black velvet cloth.",
    "The town council posted the meeting agenda beside the door.",
    "A sailor tied the knot twice and checked the mooring line.",
    "The chemist rinsed a beaker and noted the clear solution.",
    "A reporter compared interview notes with the public schedule.",
    "The greenhouse fans turned slowly above rows of tomato plants.",
    "A sculptor packed chisels into a canvas roll after dusk.",
    "The archive box contained letters, photographs, and a theater program.",
    "A surveyor read the tripod level before crossing the field.",
    "The cafe owner balanced accounts after the last table left.",
    "A pilot reviewed the route while mechanics checked the tires.",
    "The clock tower bell sounded once across the market square.",
]


def build_needle_haystack() -> list[dict]:
    """Generate 100 items: 34 at ~2k tokens, 33 at ~4k, 33 at ~8k context; haystack = repeated paragraphs of seeded filler text from a fixed 50-sentence pool; needle = 'The secret code for {randomword} is {random 6-digit number}.' inserted at a seeded random depth; question asks for the code; scorer=`exact_match_normalized`, max_tokens=16."""
    rng = random.Random(config.SEED)
    # Sentence-level word targets map to roughly 2.4k, 4.8k, and 7.7k
    # Qwen tokens after chat formatting, keeping the final bucket under ctx=8192.
    lengths = [(2000, 34), (4000, 33), (6400, 33)]
    rows: list[dict] = []
    for approx_words, count in lengths:
        for _ in range(count):
            key = "".join(rng.choice(string.ascii_lowercase) for _ in range(8))
            code = str(rng.randint(100000, 999999))
            target_words = approx_words
            sentences: list[str] = []
            while len(" ".join(sentences).split()) < target_words:
                sentences.append(rng.choice(FILLER_SENTENCES))
            needle = f"The secret code for {key} is {code}."
            insert_at = rng.randrange(len(sentences))
            sentences.insert(insert_at, needle)
            haystack = " ".join(sentences)
            prompt = chat_prompt(f"Read the text and answer the question.\n\n{haystack}\n\nQuestion: What is the secret code for {key}?\nAnswer with only the code.")
            rows.append(
                item(
                    probe="needle_haystack",
                    index=len(rows),
                    typ="generate",
                    prompt=prompt,
                    choices=None,
                    answer=code,
                    scorer="exact_match_normalized",
                    max_tokens=16,
                )
            )
    return rows


WORDS_200 = [
    "abacus", "ability", "absorb", "academy", "account", "acorn", "adapter", "admire", "adviser", "airport",
    "algebra", "almond", "anchor", "animal", "answer", "apology", "archive", "artist", "aspect", "atlas",
    "autumn", "bakery", "balance", "banana", "barrel", "basket", "beacon", "beetle", "benefit", "bicycle",
    "blanket", "blossom", "border", "bottle", "branch", "bridge", "bronze", "bucket", "button", "cabinet",
    "camera", "candle", "canvas", "captain", "carpet", "castle", "caution", "celery", "center", "ceramic",
    "chamber", "chance", "channel", "charter", "cheese", "cherry", "circle", "citizen", "clarity", "climate",
    "closet", "coffee", "collar", "colony", "column", "comedy", "compass", "concert", "cookie", "copper",
    "corner", "cotton", "cradle", "credit", "cricket", "crystal", "culture", "curtain", "custom", "damage",
    "dancer", "danger", "debate", "decade", "degree", "desert", "design", "detail", "doctor", "dragon",
    "drawer", "driver", "editor", "effect", "effort", "engine", "estate", "fabric", "factor", "family",
    "farmer", "feather", "fellow", "filter", "finger", "flower", "forest", "format", "friend", "future",
    "garden", "garlic", "gentle", "glance", "goblet", "golden", "gravel", "guitar", "hammer", "harbor",
    "hazard", "height", "helmet", "honest", "hunger", "impact", "insect", "island", "jacket", "jungle",
    "kernel", "kitten", "ladder", "lantern", "laptop", "leader", "legend", "letter", "linen", "lizard",
    "magnet", "market", "marble", "memory", "method", "mirror", "moment", "mother", "museum", "napkin",
    "needle", "number", "object", "office", "orange", "oxygen", "packet", "palace", "parent", "pencil",
    "pepper", "planet", "pocket", "poetry", "policy", "powder", "praise", "purple", "rabbit", "reason",
    "record", "rescue", "rhythm", "ribbon", "rocket", "saddle", "safety", "salmon", "sample", "school",
    "screen", "season", "shadow", "signal", "silver", "simple", "sister", "smooth", "socket", "spring",
    "square", "station", "stream", "summer", "system", "tablet", "temple", "theory", "ticket", "tomato",
    "travel", "tunnel", "vacuum", "valley", "velvet", "vendor", "violet", "vision", "volume", "wallet",
    "wander", "window", "winter", "wonder", "yellow", "yogurt", "zephyr", "zipper", "zodiac", "zucchini",
]


def build_char_manipulation() -> list[dict]:
    """Generate 100 items: 50 'Spell {word} backwards' and 50 'How many times does the letter {c} appear in {word}?' using words of length 5-12 from a fixed embedded 200-word list; scorers `exact_match_normalized` / `exact_match_int`, max_tokens=32."""
    rng = random.Random(config.SEED)
    words = [word for word in WORDS_200 if 5 <= len(word) <= 12]
    rows: list[dict] = []
    for word in rng.sample(words, 50):
        prompt = chat_prompt(f"Spell {word} backwards. Output only the reversed word.")
        rows.append(item(probe="char_manipulation", index=len(rows), typ="generate", prompt=prompt, choices=None, answer=word[::-1], scorer="exact_match_normalized", max_tokens=32))
    for word in rng.sample(words, 50):
        letter = rng.choice(word)
        count = word.count(letter)
        prompt = chat_prompt(f"How many times does the letter {letter} appear in {word}? Output only the integer.")
        rows.append(item(probe="char_manipulation", index=len(rows), typ="generate", prompt=prompt, choices=None, answer=count, scorer="exact_match_int", max_tokens=32))
    return rows


TRANSLATION_PAIRS = [
    ("the red house", "das rote Haus"), ("a small cat", "eine kleine Katze"), ("the blue car", "das blaue Auto"), ("good morning", "guten Morgen"),
    ("thank you", "danke"), ("the old tree", "der alte Baum"), ("a cold drink", "ein kaltes Getränk"), ("the black dog", "der schwarze Hund"),
    ("my new book", "mein neues Buch"), ("the open door", "die offene Tür"), ("a long road", "eine lange Straße"), ("the white flower", "die weiße Blume"),
    ("fresh bread", "frisches Brot"), ("the green garden", "der grüne Garten"), ("a warm room", "ein warmes Zimmer"), ("the young teacher", "der junge Lehrer"),
    ("the quiet street", "die ruhige Straße"), ("a clean table", "ein sauberer Tisch"), ("the bright sun", "die helle Sonne"), ("a heavy bag", "eine schwere Tasche"),
    ("the fast train", "der schnelle Zug"), ("a short letter", "ein kurzer Brief"), ("the round window", "das runde Fenster"), ("a friendly woman", "eine freundliche Frau"),
    ("the tall man", "der große Mann"), ("a silver spoon", "ein silberner Löffel"), ("the empty bottle", "die leere Flasche"), ("a happy child", "ein glückliches Kind"),
    ("the dark night", "die dunkle Nacht"), ("a yellow bird", "ein gelber Vogel"), ("the clean kitchen", "die saubere Küche"), ("a quiet song", "ein leises Lied"),
    ("the brown chair", "der braune Stuhl"), ("a new idea", "eine neue Idee"), ("the last page", "die letzte Seite"), ("a cold morning", "ein kalter Morgen"),
    ("the first question", "die erste Frage"), ("a simple answer", "eine einfache Antwort"), ("the large city", "die große Stadt"), ("a beautiful picture", "ein schönes Bild"),
    ("the small village", "das kleine Dorf"), ("a hot meal", "eine warme Mahlzeit"), ("the clear water", "das klare Wasser"), ("a deep river", "ein tiefer Fluss"),
    ("the high mountain", "der hohe Berg"), ("a soft pillow", "ein weiches Kissen"), ("the sweet apple", "der süße Apfel"), ("a sharp knife", "ein scharfes Messer"),
    ("the quiet library", "die ruhige Bibliothek"), ("a strong horse", "ein starkes Pferd"), ("the golden ring", "der goldene Ring"), ("a gray cloud", "eine graue Wolke"),
    ("the loud music", "die laute Musik"), ("a slow computer", "ein langsamer Computer"), ("the final result", "das endgültige Ergebnis"), ("a useful tool", "ein nützliches Werkzeug"),
    ("the right hand", "die rechte Hand"), ("a clean shirt", "ein sauberes Hemd"), ("the left shoe", "der linke Schuh"), ("a quiet evening", "ein ruhiger Abend"),
    ("the busy station", "der belebte Bahnhof"), ("a red apple", "ein roter Apfel"), ("the blue sky", "der blaue Himmel"), ("a green bottle", "eine grüne Flasche"),
    ("the warm coat", "der warme Mantel"), ("a white wall", "eine weiße Wand"), ("the black hat", "der schwarze Hut"), ("a yellow flower", "eine gelbe Blume"),
    ("the old bridge", "die alte Brücke"), ("a new phone", "ein neues Telefon"), ("the small plate", "der kleine Teller"), ("a big problem", "ein großes Problem"),
    ("the cold soup", "die kalte Suppe"), ("a warm bed", "ein warmes Bett"), ("the clean floor", "der saubere Boden"), ("a dirty window", "ein schmutziges Fenster"),
    ("the slow river", "der langsame Fluss"), ("a fast runner", "ein schneller Läufer"), ("the young doctor", "der junge Arzt"), ("a clever student", "ein kluger Student"),
    ("the old newspaper", "die alte Zeitung"), ("a quiet voice", "eine leise Stimme"), ("the bright lamp", "die helle Lampe"), ("a dark room", "ein dunkles Zimmer"),
    ("the fresh milk", "die frische Milch"), ("a full glass", "ein volles Glas"), ("the empty box", "die leere Schachtel"), ("a heavy stone", "ein schwerer Stein"),
    ("the light jacket", "die leichte Jacke"), ("a long sentence", "ein langer Satz"), ("the short answer", "die kurze Antwort"), ("a round table", "ein runder Tisch"),
    ("the square room", "der quadratische Raum"), ("a friendly dog", "ein freundlicher Hund"), ("the quiet park", "der ruhige Park"), ("a small mistake", "ein kleiner Fehler"),
    ("the open book", "das offene Buch"), ("a closed door", "eine geschlossene Tür"), ("the sunny day", "der sonnige Tag"), ("a rainy night", "eine regnerische Nacht"),
]


def build_translation_ende() -> list[dict]:
    """100 fixed EN->DE phrase pairs embedded as a literal list in the source (simple unambiguous phrases, e.g. 'the red house'->'das rote Haus'); prompt='Translate to German. Output only the translation.'; scorer=`exact_match_normalized` (case-insensitive, accepts answer with/without article only if listed in aliases), max_tokens=32."""
    rows: list[dict] = []
    for english, german in TRANSLATION_PAIRS[: config.N_ITEMS_PER_PROBE]:
        prompt = chat_prompt(f"Translate to German. Output only the translation.\n\n{english}")
        rows.append(item(probe="translation_ende", index=len(rows), typ="generate", prompt=prompt, choices=None, answer=german, scorer="exact_match_normalized", max_tokens=32))
    return rows


def build_mmlu_subset() -> list[dict]:
    """25 items each from 4 configs of `datasets.load_dataset('cais/mmlu', cfg, split='test')`: `high_school_mathematics`, `college_biology`, `us_foreign_policy`, `formal_logic`; type='loglik'; choices = ' {choice_text}' continuations after a 'Question: ... Answer:' stem."""
    configs = ["high_school_mathematics", "college_biology", "us_foreign_policy", "formal_logic"]
    rows: list[dict] = []
    for cfg in configs:
        ds = load_dataset("cais/mmlu", cfg, split="test")
        for row in ds.select(range(25)):
            stem = f"Question: {row['question']}\nAnswer:"
            choices = [f" {choice}" for choice in row["choices"]]
            rows.append(item(probe="mmlu_subset", index=len(rows), typ="loglik", prompt=stem, choices=choices, answer=int(row["answer"]), scorer="loglik_choice", max_tokens=0))
    return rows


BUILDERS = {
    "arithmetic": build_arithmetic,
    "trivia_recall": build_trivia_recall,
    "multihop": build_multihop,
    "code_humaneval": build_code_humaneval,
    "instruction_format": build_instruction_format,
    "logical_deduction": build_logical_deduction,
    "winogrande": build_winogrande,
    "blimp_grammar": build_blimp_grammar,
    "needle_haystack": build_needle_haystack,
    "char_manipulation": build_char_manipulation,
    "translation_ende": build_translation_ende,
    "mmlu_subset": build_mmlu_subset,
}


def validate_items(probe: str, rows: list[dict]) -> None:
    if len(rows) != config.N_ITEMS_PER_PROBE:
        raise ValueError(f"{probe}: expected {config.N_ITEMS_PER_PROBE} items, got {len(rows)}")
    ids = set()
    for row in rows:
        missing = {"id", "probe", "type", "prompt", "choices", "answer", "scorer", "max_tokens"} - row.keys()
        if missing:
            raise ValueError(f"{probe}: missing keys {sorted(missing)}")
        if row["id"] in ids:
            raise ValueError(f"{probe}: duplicate id {row['id']}")
        ids.add(row["id"])
        if row["probe"] != probe:
            raise ValueError(f"{probe}: bad probe value {row['probe']}")
        if row["type"] not in {"generate", "loglik", "code"}:
            raise ValueError(f"{probe}: bad type {row['type']}")
        if row["type"] == "loglik":
            if not row["choices"] or not isinstance(row["choices"], list):
                raise ValueError(f"{probe}: loglik item lacks choices")
            if not isinstance(row["answer"], int) or not (0 <= row["answer"] < len(row["choices"])):
                raise ValueError(f"{probe}: invalid loglik answer {row['answer']}")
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
    for probe_name in config.PROBE_NAMES:
        rows = BUILDERS[probe_name]()
        validate_items(probe_name, rows)
        out_path = config.PROBES_DIR / f"{probe_name}.jsonl"
        write_jsonl(out_path, rows)
        print(f"wrote {out_path} ({len(rows)} items)")


if __name__ == "__main__":
    main()
