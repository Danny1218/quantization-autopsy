from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def strip_markdown_fences(completion: str) -> str:
    text = completion.strip()
    fenced = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return text


def run_humaneval(completion: str, exec_payload: dict) -> bool:
    code = strip_markdown_fences(completion)
    prompt = exec_payload["prompt"]
    test = exec_payload["test"]
    entry_point = exec_payload["entry_point"]
    source = f"{prompt.rstrip()}\n{code}\n\n{test}\n\ncheck({entry_point})\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(source)
            tmp_path = Path(tmp.name)
        result = subprocess.run(
            [sys.executable, str(tmp_path)],
            timeout=10,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        return result.returncode == 0
    except Exception:
        return False
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
