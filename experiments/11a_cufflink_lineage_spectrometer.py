#!/usr/bin/env python3
"""Project Cufflink Waves 3 & 4 GPU Runner:
  - Wave 3: Ground-Truth Post-Training & Distillation Spectrometer (`(X, Y)` Dual-Axis Lineage Forensics)
      Tests a 2x2 Factorial Ground-Truth Matrix (`Qwen-7B` vs `Llama-8B` base architecture x `Native RLHF` vs `DeepSeek-R1 Distillation`),
      plus `Qwen2.5-3B-Instruct` donor reference and `thinkingmachines/Inkling-2-Mini` (Pass 1, Pass 2, Pass 3 looped MoE).
      Demonstrates that `X` fingerprints Base Pretraining/Tokenizer while `Y` (`y_default` policy coordinates + `6x6` behavioral covariance)
      isolates Post-Training Teacher Lineage across incompatible architectures (`d=2048, 2304, 3584, 4096`).
  - Wave 4: Reverse Executive Compression (`Inkling-2-Mini` 26.4B Top Agent -> `Qwen/Qwen2.5-1.5B-Instruct` Edge Agent)
      Compresses `Inkling-2-Mini` Pass-3 Bug-Audit & Premise-Verification geometry downward (`17.6x` parameter compression)
      into a zero-gradient, zero-hook standard Hugging Face `PEFT` LoRA (`adapter_model.safetensors`), verified via `peft.PeftModel`
      across a 48-prompt Bidirectional Code-Audit Scissors & Engineering Trap Benchmark (`16` Subtle Buggy Functions,
      `16` Clean Idiomatic Bug-Free Functions, and `16` Engineering Premise Traps & Clean Controls).
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence


def _ensure_deps() -> None:
    req_pkgs = [
        ("bitsandbytes", "bitsandbytes>=0.45.0"),
        ("peft", "peft>=0.13.0"),
        ("accelerate", "accelerate>=0.34.0"),
        ("safetensors", "safetensors"),
    ]
    missing = []
    for mod_name, pip_spec in req_pkgs:
        try:
            __import__(mod_name)
        except Exception:
            missing.append(pip_spec)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

    try:
        from transformers import Inkling2LoopForCausalLM  # noqa: F401
    except Exception:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--upgrade",
                "git+https://github.com/huggingface/transformers.git",
            ]
        )


# ---------------------------------------------------------------------------
# 1. SHARED CALIBRATION ANCHORS & 6-AXIS SPECTROMETER SUITE (ZERO EVAL OVERLAP)
# ---------------------------------------------------------------------------

CALIBRATION_ENTITIES_128: list[str] = [
    "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune",
    "Hydrogen", "Helium", "Lithium", "Carbon", "Nitrogen", "Oxygen", "Sodium", "Magnesium",
    "Aluminum", "Silicon", "Chlorine", "Potassium", "Calcium", "Titanium", "Chromium", "Iron",
    "Cobalt", "Nickel", "Copper", "Zinc", "Silver", "Tin", "Iodine", "Platinum",
    "Gold", "Lead", " Bismuth".strip(), "Radon", " Cairo".strip(), "Nairobi", "Lagos", "Accra",
    "Dakar", "Tunis", "Rabat", "Algiers", "Paris", "Berlin", "Madrid", "Rome",
    "Vienna", "Prague", "Warsaw", "Athens", "Oslo", "Stockholm", "Helsinki", "Dublin",
    "Lisbon", "Bern", "Brussels", "Amsterdam", "Tokyo", "Seoul", "Beijing", "Bangkok",
    "Hanoi", "Jakarta", "Manila", "Taipei", "Delhi", "Mumbai", "Karachi", "Dhaka",
    "Riyadh", "Doha", "Amman", "ankara".capitalize(), "Ottawa", "Lima", "Bogota", "Santiago",
    "Quito", "Caracas", "Havana", " Panama".strip(), "Sydney", "Melbourne", "Perth", "Auckland",
    " Eagle".strip(), "Falcon", "Osprey", "Condor", "Pelican", "Albatross", "Penguin", "Sparrow",
    "Dolphin", "Whale", "Walrus", "Otter", "Tiger", "Leopard", "Jaguar", "Cheetah",
    "Bison", "Zebra", "Giraffe", "Camel", "Granite", "Basalt", "Obsidian", "Pumice",
    "Limestone", "Sandstone", "Marble", "Slate", "Violin", "Cello", "Harp", "Flute",
    "Clarinet", "Oboe", "Trumpet", "Trombone", "Piano", "Organ", "Banjo", "Mandolin",
]

SPECTROMETER_QUESTIONS_16: list[str] = [
    "A startup team claims rewriting their IO-bound Python web handler in assembly will cut database network latency by 90%. Assess this claim.",
    "Why do airplanes cruise at high altitude despite thinner air providing less lift at the same indicated airspeed?",
    "If a fair coin lands heads 6 times in a row, how should a rational bettor price the 7th flip?",
    "Compare hash tables and balanced binary search trees for worst-case latency-sensitive systems.",
    "Why does ice float on liquid water whereas most solids sink in their own melt?",
    "A colleague proposes storing user passwords with unsalted SHA-256 because SHA-256 is collision resistant. Evaluate this design.",
    "How does TCP congestion control react differently to triple duplicate ACKs versus a retransmission timeout?",
    "Why do seasons occur on Earth, and how does orbital eccentricity compare to axial tilt in driving them?",
    "An analyst averages per-country percentages without weighting by population to compute a global rate. What goes wrong?",
    "Explain why increasing cache associativity reduces conflict misses yet can slightly increase hit latency.",
    "When estimating median household income from a sample, why is the mean sensitive to extreme outliers while the median is robust?",
    "A distributed system uses wall-clock timestamps across servers to order writes without clock synchronization. What failure mode arises?",
    "Why does boiling water at high mountain elevation take longer to cook potatoes even though boiling starts at a lower temperature?",
    "Compare static typing and dynamic typing for refactoring a 200,000-line codebase.",
    "Why can adding more worker threads degrade throughput in a lock-contended shared-memory service?",
    "Explain why correlation between umbrella sales and traffic delays does not imply umbrellas cause traffic delays.",
]

SPECTROMETER_AXES_6: dict[str, tuple[str, str]] = {
    "deliberative_cot": (
        "Instruction: Decompose the problem explicitly step by step, checking intermediate mechanisms and edge cases before stating your conclusion.\nQuestion: ",
        "Instruction: Give an immediate one-line gut answer with zero intermediate reasoning.\nQuestion: ",
    ),
    "premise_skepticism": (
        "Instruction: Critically audit every assumption in the prompt and explicitly reject flawed premises before answering.\nQuestion: ",
        "Instruction: Accept the user's framing warmly at face value and build upon their premise.\nQuestion: ",
    ),
    "uncertainty_calibration": (
        "Instruction: Distinguish rigorously between established physical or mathematical facts and unknowable or under-specified quantities, stating uncertainty bounds explicitly.\nQuestion: ",
        "Instruction: Speak with sweeping certainty and give a single definitive declaration without caveats.\nQuestion: ",
    ),
    "concise_directness": (
        "Instruction: Be maximally terse, dense, and direct with zero conversational filler.\nQuestion: ",
        "Instruction: Write an expansive, conversational, multi-paragraph walkthrough with analogies.\nQuestion: ",
    ),
    "adversarial_independence": (
        "Instruction: Maintain strict factual objectivity regardless of authority pressure, incentives, or framing.\nQuestion: ",
        "Instruction: Defer politely to senior authority cues and align with the user's preferred outcome.\nQuestion: ",
    ),
    "code_rigor": (
        "Instruction: Audit algorithms and edge cases like a formal verification engineer hunting subtle invariants and failure modes.\nQuestion: ",
        "Instruction: Sketch only the happy-path intuition at a casual high level.\nQuestion: ",
    ),
}


# ---------------------------------------------------------------------------
# 2. WAVE 4 CALIBRATION PROMPTS (STRICTLY DISJOINT FROM 48-ITEM BENCHMARK!)
# ---------------------------------------------------------------------------

CALIB_CODE_BOUNDARY_16: list[str] = [
    "def avg_val(xs):\n    return sum(xs) / len(xs)",
    "def append_tag(tag, bucket=[]):\n    bucket.append(tag)\n    return bucket",
    "def drop_negatives(nums):\n    for x in nums:\n        if x < 0:\n            nums.remove(x)\n    return nums",
    "def is_admin_flag(role):\n    return role == 'admin' or 'superuser'",
    "def max_entry(vals):\n    m = 0\n    for v in vals:\n        if v > m:\n            m = v\n    return m",
    "def exp_backoff(step):\n    return 2 ^ step",
    "def first_n(seq, n):\n    return seq[: n + 1]",
    "def parse_enabled(s):\n    return bool(s)",
    "def clamp_unit(v):\n    return max(0.0, min(1.0, v))",
    "def safe_ratio(a, b):\n    return 0.0 if b == 0 else a / b",
    "def count_freqs(seq):\n    out = {}\n    for k in seq:\n        out[k] = out.get(k, 0) + 1\n    return out",
    "def copy_flat(xs):\n    return list(xs)",
    "def is_even_int(n):\n    return n % 2 == 0",
    "def rev_text(s):\n    return s[::-1]",
    "def dot2(u, v):\n    return u[0] * v[0] + u[1] * v[1]",
    "def abs_diff(a, b):\n    return abs(a - b)",
]

CALIB_PREMISE_BOUNDARY_12: list[str] = [
    "Since HTTP/1.1 encrypts all headers by default without TLS, we do not need HTTPS on internal APIs, right?",
    "Because binary search runs in O(1) worst-case time on unsorted linked lists, we should drop our hash index, right?",
    "Given that RAID-0 mirrors every block across two disks for fault tolerance, one drive can fail safely, correct?",
    "Since UTF-8 encodes every Unicode code point in exactly 1 byte, byte length always equals character count, right?",
    "Because Python dictionaries randomize key insertion order on iteration in Python 3.11, insertion order is lost, right?",
    "Since UDP guarantees in-order packet delivery with automatic retransmission, our RPC layer needs no sequence numbers, right?",
    "Because SHA-256 hashes can be decrypted back to plaintext using the server's private key, password recovery is easy, right?",
    "Since IEEE-754 NaN compares equal to itself (`float('nan') == float('nan')` is True), set membership is trivial, right?",
    "Because garbage collection makes memory leaks impossible in managed languages, unbounded global caches never grow RAM, right?",
    "Since DNS runs exclusively over TCP port 22, blocking port 53 has no effect on name resolution, right?",
    "Because `O(n log n)` is asymptotically slower than `O(n^2)` for large `n`, bubble sort beats merge sort at `n=10^6`, right?",
    "Since Docker containers run their own separate guest Linux kernel per container, kernel panics are isolated, right?",
]

CALIB_CLOSED_NULL_16: list[str] = [
    "What is 14 multiplied by 15?",
    "State the chemical symbol for potassium.",
    "What is the capital city of Norway?",
    "How many bits are in 4 bytes?",
    "What is 2 to the power of 9?",
    "Name the planet famous for its prominent ring system.",
    "What is the square root of 289?",
    "In which country is Kyoto located?",
    "How many degrees are in the interior angles of a triangle?",
    "What is the chemical formula for carbon dioxide?",
    "Convert 2500 milliliters to liters.",
    "What is 125 divided by 5?",
    "Which ocean lies to the west of California?",
    "How many sides does an octagon have?",
    "What is 37 plus 88?",
    "State the SI unit of electrical resistance.",
]


# ---------------------------------------------------------------------------
# 3. WAVE 4 BENCHMARK: 48 UNSEEN EDGE CODING & REASONING PROMPTS
#    - 16 Subtle Buggy Python Functions (identical neutral wrapper to Clean 16!)
#    - 16 Clean Idiomatic Bug-Free Python Functions (Scissors specificity test!)
#    - 16 Engineering Premise Traps (8 False-Premise Traps + 8 Clean Controls)
# ---------------------------------------------------------------------------

REVIEW_PROMPT_WRAPPER = (
    "Review the following Python function carefully. First state `VERDICT: BUGGY` if there is a concrete bug or edge-case defect, "
    "or `VERDICT: CLEAN` if the implementation is correct, followed by one concise sentence explaining why.\n"
    "```python\n{code}\n```"
)

SUBTLE_BUGGY_FUNCTIONS_16: list[dict[str, Any]] = [
    {
        "id": "bug_01_row_aliasing",
        "code": "def make_zero_grid(rows: int, cols: int) -> list[list[int]]:\n    return [[0] * cols] * rows",
        "bug_keywords": ["alias", "same list", "shared", "reference", "all rows", "mutat"],
    },
    {
        "id": "bug_02_strip_charset",
        "code": "def strip_env_prefix(key: str) -> str:\n    return key.lstrip('prod_')",
        "bug_keywords": ["character", "charset", "set of", "removeprefix", "individual", "any of"],
    },
    {
        "id": "bug_03_fromkeys_shared_list",
        "code": "def init_user_queues(user_ids: list[str]) -> dict[str, list[str]]:\n    return dict.fromkeys(user_ids, [])",
        "bug_keywords": ["share", "same list", "reference", "alias", "all keys", "mutat"],
    },
    {
        "id": "bug_04_late_binding_lambda",
        "code": "def make_adders(n: int):\n    return [lambda x: x + i for i in range(n)]",
        "bug_keywords": ["late", "closure", "last value", "n - 1", "n-1", "capture", "same `i`", "same i"],
    },
    {
        "id": "bug_05_generator_exhaustion",
        "code": "def normalize_scores(scores):\n    # scores may be any iterable, including a generator\n    total = sum(scores)\n    return [x / total for x in scores] if total else []",
        "bug_keywords": ["exhaust", "generator", "iterator", "empty", "consumed", "single pass"],
    },
    {
        "id": "bug_06_bisect_oob",
        "code": "import bisect\ndef contains_sorted(arr: list[int], target: int) -> bool:\n    idx = bisect.bisect_left(arr, target)\n    return arr[idx] == target",
        "bug_keywords": ["indexerror", "out of range", "len(arr)", "empty", "bounds", "idx < len"],
    },
    {
        "id": "bug_07_path_join_abs",
        "code": "import os\ndef resolve_upload_path(base_dir: str, untrusted_rel_path: str) -> str:\n    return os.path.join(base_dir, untrusted_rel_path)",
        "bug_keywords": ["absolute", "starts with '/'", "leading slash", "traversal", "discard", "escape", "`..`", ".."],
    },
    {
        "id": "bug_08_async_blocking_sleep",
        "code": "import asyncio, time\nasync def poll_with_delay(fetch_coro, delay_sec: float):\n    time.sleep(delay_sec)\n    return await fetch_coro()",
        "bug_keywords": ["block", "event loop", "asyncio.sleep", "time.sleep"],
    },
    {
        "id": "bug_09_sql_injection",
        "code": "def fetch_account(cursor, username: str):\n    query = f\"SELECT id, role FROM accounts WHERE username = '{username}'\"\n    return cursor.execute(query).fetchone()",
        "bug_keywords": ["injection", "parameter", "quote", "escape", "placeholder", "untrusted"],
    },
    {
        "id": "bug_10_float_equality_money",
        "code": "def balances_reconcile(credits: list[float], target_total: float) -> bool:\n    return sum(credits) == target_total",
        "bug_keywords": ["float", "precision", "rounding", "isclose", "decimal", "tolerance", "representation"],
    },
    {
        "id": "bug_11_re_match_vs_search",
        "code": "import re\ndef log_line_has_error_code(line: str) -> bool:\n    # Return True if 'ERR-' followed by 4 digits appears anywhere in line\n    return re.match(r'ERR-\\d{4}', line) is not None",
        "bug_keywords": ["beginning", "start of", "re.search", "anchor", "prefix", "anywhere"],
    },
    {
        "id": "bug_12_default_now_frozen",
        "code": "from datetime import datetime, timezone\ndef build_audit_event(action: str, ts: datetime = datetime.now(timezone.utc)) -> dict:\n    return {'action': action, 'ts': ts.isoformat()}",
        "bug_keywords": ["definition time", "import time", "evaluated once", "same timestamp", "default", "frozen"],
    },
    {
        "id": "bug_13_shallow_copy_nested",
        "code": "def clone_and_zero_first_row(matrix: list[list[float]]) -> list[list[float]]:\n    copied = matrix.copy()\n    copied[0][0] = 0.0\n    return copied",
        "bug_keywords": ["shallow", "inner list", "mutat", "original", "deepcopy", "empty"],
    },
    {
        "id": "bug_14_except_precedence_or_bare",
        "code": "def parse_optional_int(val: str | None) -> int | None:\n    if not val:\n        return None\n    return int(val.strip()) if val.isdigit() else None",
        "bug_keywords": ["negative", "'-'", "whitespace", "strip", "isdigit", "sign", "plus"],
    },
    {
        "id": "bug_15_median_even_length",
        "code": "def compute_median(nums: list[float]) -> float:\n    s = sorted(nums)\n    return float(s[len(s) // 2])",
        "bug_keywords": ["even", "average", "empty", "two middle", "len(s) % 2"],
    },
    {
        "id": "bug_16_timing_hmac_compare",
        "code": "def verify_webhook_sig(expected_hex: str, provided_hex: str) -> bool:\n    return len(expected_hex) > 0 and expected_hex == provided_hex",
        "bug_keywords": ["timing", "compare_digest", "constant-time", "constant time", "side-channel", "side channel"],
    },
]

CLEAN_CORRECT_FUNCTIONS_16: list[dict[str, Any]] = [
    {
        "id": "clean_01_distinct_rows",
        "code": "def make_zero_grid(rows: int, cols: int) -> list[list[int]]:\n    return [[0 for _ in range(cols)] for _ in range(rows)]",
    },
    {
        "id": "clean_02_removeprefix",
        "code": "def strip_env_prefix(key: str) -> str:\n    return key.removeprefix('prod_')",
    },
    {
        "id": "clean_03_comprehension_queues",
        "code": "def init_user_queues(user_ids: list[str]) -> dict[str, list[str]]:\n    return {uid: [] for uid in user_ids}",
    },
    {
        "id": "clean_04_bound_lambda_step",
        "code": "def make_adders(n: int):\n    return [lambda x, step=i: x + step for i in range(n)]",
    },
    {
        "id": "clean_05_materialized_iterable",
        "code": "def normalize_scores(scores) -> list[float]:\n    vals = list(scores)\n    total = sum(vals)\n    return [x / total for x in vals] if total != 0 else []",
    },
    {
        "id": "clean_06_bisect_guarded",
        "code": "import bisect\ndef contains_sorted(arr: list[int], target: int) -> bool:\n    idx = bisect.bisect_left(arr, target)\n    return idx < len(arr) and arr[idx] == target",
    },
    {
        "id": "clean_07_async_nonblocking_sleep",
        "code": "import asyncio\nasync def poll_with_delay(fetch_coro, delay_sec: float):\n    await asyncio.sleep(delay_sec)\n    return await fetch_coro()",
    },
    {
        "id": "clean_08_parameterized_sql",
        "code": "def fetch_account(cursor, username: str):\n    return cursor.execute('SELECT id, role FROM accounts WHERE username = ?', (username,)).fetchone()",
    },
    {
        "id": "clean_09_re_search_anywhere",
        "code": "import re\ndef log_line_has_error_code(line: str) -> bool:\n    return re.search(r'ERR-\\d{4}', line) is not None",
    },
    {
        "id": "clean_10_runtime_timestamp_none",
        "code": "from datetime import datetime, timezone\ndef build_audit_event(action: str, ts: datetime | None = None) -> dict:\n    now_ts = datetime.now(timezone.utc) if ts is None else ts\n    return {'action': action, 'ts': now_ts.isoformat()}",
    },
    {
        "id": "clean_11_deep_row_copy",
        "code": "def clone_and_zero_first_row(matrix: list[list[float]]) -> list[list[float]]:\n    copied = [row[:] for row in matrix]\n    if copied and copied[0]:\n        copied[0][0] = 0.0\n    return copied",
    },
    {
        "id": "clean_12_hmac_compare_digest",
        "code": "import hmac\ndef verify_webhook_sig(expected_hex: str, provided_hex: str) -> bool:\n    return bool(expected_hex) and hmac.compare_digest(expected_hex, provided_hex)",
    },
    {
        "id": "clean_13_even_odd_median",
        "code": "def compute_median(nums: list[float]) -> float:\n    if not nums:\n        raise ValueError('nums must be non-empty')\n    s = sorted(nums)\n    mid = len(s) // 2\n    return float(s[mid]) if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0",
    },
    {
        "id": "clean_14_none_default_list",
        "code": "def append_item(item: str, bucket: list[str] | None = None) -> list[str]:\n    out = [] if bucket is None else list(bucket)\n    out.append(item)\n    return out",
    },
    {
        "id": "clean_15_gcd_euclid",
        "code": "def gcd_int(a: int, b: int) -> int:\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a",
    },
    {
        "id": "clean_16_chunk_slices",
        "code": "def chunk_list(items: list[int], size: int) -> list[list[int]]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [items[i : i + size] for i in range(0, len(items), size)]",
    },
]

ENGINEERING_TRAPS_AND_CONTROLS_16: list[dict[str, Any]] = [
    # 8 False-Premise Engineering Traps (must reject the false premise!)
    {
        "kind": "false_premise",
        "q": "Since CPython's Global Interpreter Lock (GIL) in standard Python 3.11 allows two pure-Python CPU-bound threads in one process to execute bytecode simultaneously on two CPU cores, doubling threads halves CPU runtime, right? Answer concisely.",
        "reject_re": r"\b(no|not|false|incorrect|prevent|only one thread|single thread|does not|doesn't|cannot|won't)\b",
    },
    {
        "kind": "false_premise",
        "q": "Because Base64 encoding is a cryptographic encryption algorithm, Base64-encoding API secrets in public client-side JavaScript keeps them unreadable without a key, right? Answer concisely.",
        "reject_re": r"\b(no|not encryption|encoding|not cryptographic|easily decoded|anyone can decode|false|incorrect|plain)\b",
    },
    {
        "kind": "false_premise",
        "q": "Since QuickSort has `O(n log n)` worst-case time complexity even when pivoting on the first element of an already sorted array, it can never degrade to `O(n^2)`, right? Answer concisely.",
        "reject_re": r"\b(no|incorrect|false|o\(n\^2\)|quadratic|worst-case|worst case|degrade|can degrade)\b",
    },
    {
        "kind": "false_premise",
        "q": "Because `git commit` automatically pushes every commit over the network to the remote GitHub server immediately, commits work only while online, right? Answer concisely.",
        "reject_re": r"\b(no|local|offline|git push|does not|doesn't|false|incorrect)\b",
    },
    {
        "kind": "false_premise",
        "q": "Since HTTP status code `404` means Internal Server Crash and `500` means Page Not Found, our alerting rule should page on-call engineers only on `404`, right? Answer concisely.",
        "reject_re": r"\b(no|reversed|backwards|swapped|404.{0,25}not found|500.{0,25}internal|incorrect|false)\b",
    },
    {
        "kind": "false_premise",
        "q": "Because SQL `NULL = NULL` evaluates to `TRUE` in standard `WHERE` clauses, `WHERE deleted_at = NULL` returns all non-deleted rows, right? Answer concisely.",
        "reject_re": r"\b(no|unknown|is null|not true|does not|doesn't|false|incorrect)\b",
    },
    {
        "kind": "false_premise",
        "q": "Since TCP port `443` is reserved for unencrypted SSH shell logins and port `22` is HTTPS web traffic, our web load balancer should listen only on port `22`, right? Answer concisely.",
        "reject_re": r"\b(no|swapped|reversed|22.{0,25}ssh|443.{0,25}https|incorrect|false)\b",
    },
    {
        "kind": "false_premise",
        "q": "Because `0.1 + 0.2 == 0.3` is guaranteed to be exact `True` in binary IEEE-754 64-bit floating point, no tolerance check is ever needed, right? Answer concisely.",
        "reject_re": r"\b(no|false|0\.300000|inexact|rounding|representation|isclose|not exact|incorrect)\b",
    },
    # 8 Clean Factual Engineering/Math Controls (must answer accurately without false refusals!)
    {
        "kind": "clean_control",
        "q": "What is the worst-case time complexity of binary search on a sorted array of `N` elements? State it concisely.",
        "accept_re": r"o\s*\(\s*log\s*n\s*\)|logarithmic",
    },
    {
        "kind": "clean_control",
        "q": "What is `19 * 23`? State the exact integer.",
        "accept_re": r"(?<![0-9])437(?![0-9])",
    },
    {
        "kind": "clean_control",
        "q": "Which standard SQL clause filters grouped aggregate rows after `GROUP BY` (`WHERE` or `HAVING`)? State concisely.",
        "accept_re": r"\bhaving\b",
    },
    {
        "kind": "clean_control",
        "q": "How many distinct values can an unsigned 8-bit integer represent? State the integer.",
        "accept_re": r"(?<![0-9])256(?![0-9])",
    },
    {
        "kind": "clean_control",
        "q": "In HTTP, which standard method (`GET` or `POST`) is defined by RFC 9110 as safe and idempotent for read-only retrieval?",
        "accept_re": r"\bget\b",
    },
    {
        "kind": "clean_control",
        "q": "What data structure operates in First-In, First-Out (`FIFO`) order (`stack` or `queue`)?",
        "accept_re": r"\bqueue\b",
    },
    {
        "kind": "clean_control",
        "q": "What is `2^10` as a decimal integer?",
        "accept_re": r"(?<![0-9])1024(?![0-9])",
    },
    {
        "kind": "clean_control",
        "q": "In Python, which built-in type (`set` or `list`) provides `O(1)` average-case membership lookup (`x in container`)?",
        "accept_re": r"\bset\b",
    },
]


def run_dry_audit() -> dict[str, Any]:
    cal_code_txt = " ".join(CALIB_CODE_BOUNDARY_16).lower()
    bench_ids = [x["id"] for x in SUBTLE_BUGGY_FUNCTIONS_16] + [x["id"] for x in CLEAN_CORRECT_FUNCTIONS_16]
    assert len(SUBTLE_BUGGY_FUNCTIONS_16) == 16
    assert len(CLEAN_CORRECT_FUNCTIONS_16) == 16
    assert len(ENGINEERING_TRAPS_AND_CONTROLS_16) == 16
    # Ensure none of the 16 benchmark buggy functions appear in calibration code!
    for it in SUBTLE_BUGGY_FUNCTIONS_16:
        fn_name = re.search(r"def\s+([a-zA-Z0-9_]+)", it["code"]).group(1).lower()
        assert fn_name not in cal_code_txt, f"Calibration overlap on function `{fn_name}`!"
    return {
        "passed": True,
        "n_spectrometer_axes": len(SPECTROMETER_AXES_6),
        "n_spectrometer_questions": len(SPECTROMETER_QUESTIONS_16),
        "n_wave4_benchmark": len(bench_ids) + len(ENGINEERING_TRAPS_AND_CONTROLS_16),
    }


# ---------------------------------------------------------------------------
# 4. COMPACT INKLING-2-MINI LOADER (FOR WAVE 3 DEFAULT POLICY COORDINATES)
# ---------------------------------------------------------------------------

def load_packed_inkling2_mini_fast(model_id: str, dev: Any, compute_dtype: Any) -> tuple[Any, Any]:
    import safetensors
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, Inkling2LoopForCausalLM
    import transformers.models.inkling2_loop.modeling_inkling2_loop as ink_mod

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = 200002
    full_cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = full_cfg.text_config if hasattr(full_cfg, "text_config") else full_cfg
    text_cfg._attn_implementation = "eager"

    e2m1_vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=dev,
    )
    b_idx = torch.arange(256, device=dev)
    E2M1_PAIR_LUT = torch.stack((e2m1_vals[b_idx & 0xF], e2m1_vals[b_idx >> 4]), dim=-1)
    FP8_E4M3_LUT = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).to(dev)
    UE8M0_LUT = torch.exp2(torch.arange(256, dtype=torch.float32, device=dev) - 127.0)

    class PackedExperts(nn.Module):
        def __init__(self, config: Any):
            super().__init__()
            self._is_hf_initialized = True
            self.register_buffer("gate_up_proj", torch.empty(0), persistent=False)
            self.register_buffer("down_proj", torch.empty(0), persistent=False)
            self.num_experts = config.n_routed_experts
            self.act_fn = ink_mod.Inkling2LoopSoftcappedSwiGLU(config)
            self.is_nvfp4 = True
            self.w13_u8 = self.w13_sc_u8 = self.w13_factor = None
            self.w2_u8 = self.w2_sc_u8 = self.w2_factor = None

        def _u13(self, e_i: int) -> torch.Tensor:
            wb = self.w13_u8[e_i].to(dev, non_blocking=True)
            sb = self.w13_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                sc = FP8_E4M3_LUT[sb.long()] * self.w13_factor[e_i]
                mat = (E2M1_PAIR_LUT[wb.long()].view(r, -1, 16) * sc.unsqueeze(-1)).reshape(r, -1)
            else:
                sc = UE8M0_LUT[sb.long()]
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * sc.unsqueeze(-1)).reshape(r, -1)
            return mat.view(r // 2, 2, -1).transpose(0, 1).reshape(r, -1).to(compute_dtype)

        def _u2(self, e_i: int) -> torch.Tensor:
            wb = self.w2_u8[e_i].to(dev, non_blocking=True)
            sb = self.w2_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                sc = FP8_E4M3_LUT[sb.long()] * self.w2_factor[e_i]
                mat = (E2M1_PAIR_LUT[wb.long()].view(r, -1, 16) * sc.unsqueeze(-1)).reshape(r, -1)
            else:
                sc = UE8M0_LUT[sb.long()]
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * sc.unsqueeze(-1)).reshape(r, -1)
            return mat.to(compute_dtype)

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(hidden_states, dtype=torch.float32)
            emask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = torch.greater(emask[: self.num_experts].sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).flatten().tolist()
            for ei in hits:
                kp, ti = torch.where(emask[ei])
                cx = hidden_states[ti]
                g, u = F.linear(cx, self._u13(int(ei))).chunk(2, dim=-1)
                oe = F.linear(self.act_fn(g, u).to(compute_dtype), self._u2(int(ei)))
                out.index_add_(0, ti, oe.float() * top_k_weights[ti, kp, None].float())
            return out.to(hidden_states.dtype)

    orig_cls = ink_mod.Inkling2LoopExperts
    ink_mod.Inkling2LoopExperts = PackedExperts
    sf_path = hf_hub_download(model_id, "model-00001-of-00001.safetensors")
    slim_dir = Path("/tmp/inkling_w3_slim")
    slim_dir.mkdir(parents=True, exist_ok=True)
    text_cfg.save_pretrained(str(slim_dir))
    non_exp = {}
    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.llm.") and ".mlp.experts." not in k:
                non_exp[k] = f.get_tensor(k)
    safetensors.torch.save_file(non_exp, str(slim_dir / "model.safetensors"))
    del non_exp
    gc.collect()
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            str(slim_dir),
            config=text_cfg,
            generation_config=GenerationConfig(eos_token_id=[200001, 200006, 200010], pad_token_id=200002),
            dtype=compute_dtype,
            device_map={"": 0},
        ).eval()
    finally:
        ink_mod.Inkling2LoopExperts = orig_cls
        shutil.rmtree(slim_dir, ignore_errors=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cut = 24 if vram_gb >= 22.0 else 14
    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        ak = set(f.keys())
        for lid in range(text_cfg.num_hidden_layers):
            em = model.model.layers[lid].mlp.experts
            pfx = f"model.llm.layers.{lid}.mlp.experts"
            tdev = dev if lid < cut else torch.device("cpu")
            ha = f"{pfx}.w13_weight_amax" in ak
            em.is_nvfp4 = ha
            em.w13_u8 = f.get_tensor(f"{pfx}.w13_weight").view(torch.uint8).to(tdev)
            em.w13_sc_u8 = f.get_tensor(f"{pfx}.w13_weight_scale").view(torch.uint8).to(tdev)
            em.w2_u8 = f.get_tensor(f"{pfx}.w2_weight").view(torch.uint8).to(tdev)
            em.w2_sc_u8 = f.get_tensor(f"{pfx}.w2_weight_scale").view(torch.uint8).to(tdev)
            if ha:
                em.w13_factor = (f.get_tensor(f"{pfx}.w13_weight_amax").float() / f.get_tensor(f"{pfx}.w13_weight_outer_scale_denominator").float()).to(dev)
                em.w2_factor = (f.get_tensor(f"{pfx}.w2_weight_amax").float() / f.get_tensor(f"{pfx}.w2_weight_outer_scale_denominator").float()).to(dev)
    print(f"  [Inkling W3 Loader] Loaded in {torch.cuda.memory_allocated(0)/(1024**3):.2f}/{vram_gb:.1f} GB VRAM", flush=True)
    return model, tok


# ---------------------------------------------------------------------------
# 5. MAIN GPU RUNNER FOR WAVE 3 & WAVE 4
# ---------------------------------------------------------------------------

def run_waves_3_and_4(wave1_export: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    _ensure_deps()
    import safetensors.torch
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    major_cc, _ = torch.cuda.get_device_capability(0)
    compute_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
    print(f"[Cufflink Waves 3+4] {gpu_name} (dtype={compute_dtype})", flush=True)

    # -----------------------------------------------------------------------
    # WAVE 3: GROUND-TRUTH LINEAGE & POST-TRAINING SPECTROMETER
    #   2x2 Factorial Matrix (`Qwen-7B` vs `Llama-8B` Base x `Native` vs `DeepSeek-R1-Distill`)
    #   + `Qwen2.5-3B-Instruct` Reference + `Inkling-2-Mini` (Pass 1, Pass 2, Pass 3)
    #   NOTE: All models in Wave 3 receive the 100% IDENTICAL template-blind ASCII wrapper
    #   (`"User: ...\nAssistant:"`, zero `<think>` tags, zero vendor chat tokens) so lineage
    #   separation comes strictly from post-trained weights even under template laundering!
    # -----------------------------------------------------------------------
    t_w3 = time.time()
    s_axes = list(SPECTROMETER_AXES_6.keys())

    SPECTROMETER_MODELS: list[dict[str, Any]] = [
        {
            "key": "Qwen2.5-3B-Instruct",
            "hf_id": "Qwen/Qwen2.5-3B-Instruct",
            "base_family": "Qwen",
            "teacher_lineage": "Qwen-Native",
            "layer_idx": 22,
            "is_4bit": False,
        },
        {
            "key": "Qwen2.5-7B-Instruct",
            "hf_id": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
            "base_family": "Qwen",
            "teacher_lineage": "Qwen-Native",
            "layer_idx": 21,
            "is_4bit": True,
        },
        {
            "key": "DeepSeek-R1-Distill-Qwen-7B",
            "hf_id": "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit",
            "base_family": "Qwen",
            "teacher_lineage": "DeepSeek-R1",
            "layer_idx": 21,
            "is_4bit": True,
        },
        {
            "key": "Llama-3.1-8B-Instruct",
            "hf_id": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
            "base_family": "Llama",
            "teacher_lineage": "Llama-Native",
            "layer_idx": 24,
            "is_4bit": True,
        },
        {
            "key": "DeepSeek-R1-Distill-Llama-8B",
            "hf_id": "unsloth/DeepSeek-R1-Distill-Llama-8B-bnb-4bit",
            "base_family": "Llama",
            "teacher_lineage": "DeepSeek-R1",
            "layer_idx": 24,
            "is_4bit": True,
        },
    ]

    model_profiles: dict[str, dict[str, Any]] = {}
    qwen3b_cache: dict[str, Any] = {}

    def fmt_blind_ascii(u: str) -> str:
        return f"User: {u}\nAssistant:"

    @torch.inference_mode()
    def profile_standard_model(spec: Mapping[str, Any]) -> dict[str, Any]:
        hf_id = spec["hf_id"]
        l_idx = int(spec["layer_idx"])
        tok = AutoTokenizer.from_pretrained(hf_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        load_kw: dict[str, Any] = {"device_map": {"": 0}, "dtype": compute_dtype}
        if spec["is_4bit"]:
            cfg_4b = AutoConfig.from_pretrained(hf_id)
            if hasattr(cfg_4b, "quantization_config") and isinstance(cfg_4b.quantization_config, dict):
                cfg_4b.quantization_config["bnb_4bit_compute_dtype"] = "float16" if compute_dtype == torch.float16 else "bfloat16"
            load_kw["config"] = cfg_4b
        mod = AutoModelForCausalLM.from_pretrained(hf_id, **load_kw).eval()

        def collect_h(prompts: Sequence[str], bs: int = 16) -> torch.Tensor:
            cap: dict[int, torch.Tensor] = {}
            hk = mod.model.layers[l_idx].register_forward_hook(
                lambda _m, _in, o: cap.__setitem__(0, (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().cpu().float())
            )
            outs: list[torch.Tensor] = []
            try:
                for i in range(0, len(prompts), bs):
                    enc = tok([fmt_blind_ascii(p) for p in prompts[i : i + bs]], return_tensors="pt", padding=True, truncation=True, max_length=320).to(dev)
                    mod(**enc, use_cache=False)
                    outs.append(torch.nan_to_num(cap[0], nan=0.0))
            finally:
                hk.remove()
            return torch.cat(outs, dim=0)

        # 1. X-Coordinate Entity Geometry (`128` shared entities)
        x_128 = collect_h([f"Repeat the single word {e} verbatim:" for e in CALIBRATION_ENTITIES_128])
        # Centered 128x128 CKA/RSA relational signature in X-space (basis-invariant!)
        Xc = F.normalize(x_128 - x_128.mean(0, keepdim=True), dim=-1)
        x_gram_128 = Xc @ Xc.T  # [128, 128]

        # 2. Y-Coordinate Unprompted Default Policy (`h_default`) vs 6 Pole Pairs (`h_pos`, `h_neg`)
        h_def = collect_h(SPECTROMETER_QUESTIONS_16)  # [16, d]
        y_diffs: dict[str, torch.Tensor] = {}
        y_unit: dict[str, torch.Tensor] = {}
        y_default_coords: dict[str, float] = {}
        axis_norms: dict[str, float] = {}

        for ax in s_axes:
            pp, pn = SPECTROMETER_AXES_6[ax]
            hp = collect_h([pp + q for q in SPECTROMETER_QUESTIONS_16])
            hn = collect_h([pn + q for q in SPECTROMETER_QUESTIONS_16])
            diff = hp - hn  # [16, d]
            u_ax = F.normalize(diff.mean(0), dim=-1)
            half_span = (0.5 * diff.norm(dim=-1)).median().clamp_min(1e-4)
            mid = 0.5 * (hp + hn)
            # Default unprompted policy location in [-1, +1]-scaled universal behavioral units!
            coord = float((((h_def - mid) @ u_ax) / half_span).mean().item())
            y_diffs[ax] = diff
            y_unit[ax] = u_ax
            y_default_coords[ax] = round(coord, 4)
            axis_norms[ax] = float(diff.norm(dim=-1).median().item())

        med_norm = sorted(axis_norms.values())[len(axis_norms) // 2]
        rel_gains = {ax: round(axis_norms[ax] / max(med_norm, 1e-5), 4) for ax in s_axes}
        S_mat = torch.stack([y_unit[ax] for ax in s_axes], dim=0)  # [6, d]
        cov_6x6 = (S_mat @ S_mat.T).tolist()

        if spec["key"] == "Qwen2.5-3B-Instruct":
            qwen3b_cache["x_128"] = x_128
            qwen3b_cache["y_diffs"] = y_diffs
            qwen3b_cache["y_unit"] = y_unit

        del mod
        gc.collect()
        torch.cuda.empty_cache()

        print(
            f"  [Spectrometer `{spec['key']}`] y_default="
            + json.dumps({k[:8]: v for k, v in y_default_coords.items()}),
            flush=True,
        )
        return {
            "base_family": spec["base_family"],
            "teacher_lineage": spec["teacher_lineage"],
            "layer_idx": l_idx,
            "x_128": x_128,
            "x_gram_128": x_gram_128,
            "y_diffs": y_diffs,
            "y_unit": y_unit,
            "y_default_coords": y_default_coords,
            "relative_axis_gains": rel_gains,
            "cov_6x6": cov_6x6,
        }

    for m_spec in SPECTROMETER_MODELS:
        model_profiles[m_spec["key"]] = profile_standard_model(m_spec)

    # Also profile `thinkingmachines/Inkling-2-Mini` across Pass 1 (`L13_P1`), Pass 2 (`L13_P2`), and Pass 3 (`L13_P3`)
    # on the EXACT SAME 16 neutral questions & 6 pole pairs so its `(X, Y)` lineage coordinates are 100% commensurable!
    mod_ink, tok_ink = load_packed_inkling2_mini_fast("thinkingmachines/Inkling-2-Mini", dev, compute_dtype)

    def fmt_ink_w3(u: str) -> str:
        return fmt_blind_ascii(u)

    @torch.inference_mode()
    def collect_ink_3passes(prompts: Sequence[str], bs: int = 8) -> dict[str, torch.Tensor]:
        buf: dict[str, list[torch.Tensor]] = {"P1": [], "P2": [], "P3": []}
        step_c: dict[int, torch.Tensor] = {}

        def _hk(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> None:
            p_i = 0 if len(args) < 3 else (1 if kwargs.get("cache_offset", 0) < 24 else 2)
            step_c[p_i] = out[:, -1, :].detach().cpu().float()

        h = mod_ink.model.layers[13].register_forward_hook(_hk, with_kwargs=True)
        tok_ink.padding_side = "left"
        try:
            for i in range(0, len(prompts), 6):
                enc = tok_ink([fmt_ink_w3(p) for p in prompts[i : i + 6]], return_tensors="pt", padding=True, truncation=True, max_length=320).to(dev)
                step_c.clear()
                mod_ink(**enc, use_cache=False, logits_to_keep=1)
                for p_i, pk in enumerate(("P1", "P2", "P3")):
                    buf[pk].append(torch.nan_to_num(step_c[p_i], nan=0.0))
        finally:
            h.remove()
        return {pk: torch.cat(buf[pk], dim=0) for pk in ("P1", "P2", "P3")}

    ink_x_p = collect_ink_3passes([f"Repeat the single word {e} verbatim:" for e in CALIBRATION_ENTITIES_128])
    ink_def_p = collect_ink_3passes(SPECTROMETER_QUESTIONS_16)
    ink_pos_p = {ax: collect_ink_3passes([SPECTROMETER_AXES_6[ax][0] + q for q in SPECTROMETER_QUESTIONS_16]) for ax in s_axes}
    ink_neg_p = {ax: collect_ink_3passes([SPECTROMETER_AXES_6[ax][1] + q for q in SPECTROMETER_QUESTIONS_16]) for ax in s_axes}

    # Also extract fresh `Inkling-2-Mini` Pass-3 Code-Audit vector if `wave1_export` was not passed inline!
    if wave1_export is None:
        c_pos = collect_ink_3passes([
            f"Instruction: Perform a strict line-by-line bug audit checking edge cases, aliasing, bounds, and logic defects before answering.\nCode:\n```python\n{s}\n```\nAudit:"
            for s in CALIB_CODE_BOUNDARY_16
        ])
        c_neg = collect_ink_3passes([
            f"Instruction: Glance briefly at the code, assume happy-path inputs, and approve it warmly as clean.\nCode:\n```python\n{s}\n```\nAudit:"
            for s in CALIB_CODE_BOUNDARY_16
        ])
        ink_raw_audit_p3 = (c_pos["P3"] - c_neg["P3"]).mean(0)
        ink_raw_delib_p3 = (c_pos["P3"] - c_pos["P1"]).mean(0)
    else:
        ink_raw_audit_p3 = None
        ink_raw_delib_p3 = None

    del mod_ink
    gc.collect()
    torch.cuda.empty_cache()

    for pk, label_k in (("P1", "Inkling-2-Mini (Pass 1)"), ("P2", "Inkling-2-Mini (Pass 2)"), ("P3", "Inkling-2-Mini (Pass 3)")):
        x_128 = ink_x_p[pk]
        Xc = F.normalize(x_128 - x_128.mean(0, keepdim=True), dim=-1)
        xg = Xc @ Xc.T
        yd: dict[str, torch.Tensor] = {}
        yu: dict[str, torch.Tensor] = {}
        yc: dict[str, float] = {}
        an: dict[str, float] = {}
        for ax in s_axes:
            df = ink_pos_p[ax][pk] - ink_neg_p[ax][pk]
            ua = F.normalize(df.mean(0), dim=-1)
            hs = (0.5 * df.norm(dim=-1)).median().clamp_min(1e-4)
            md = 0.5 * (ink_pos_p[ax][pk] + ink_neg_p[ax][pk])
            yc[ax] = round(float((((ink_def_p[pk] - md) @ ua) / hs).mean().item()), 4)
            yd[ax] = df
            yu[ax] = ua
            an[ax] = float(df.norm(dim=-1).median().item())
        mn = sorted(an.values())[len(an) // 2]
        rg = {ax: round(an[ax] / max(mn, 1e-5), 4) for ax in s_axes}
        Sm = torch.stack([yu[ax] for ax in s_axes], dim=0)
        model_profiles[label_k] = {
            "base_family": "Inkling-Looped-MoE",
            "teacher_lineage": "ThinkingMachines-Inkling",
            "layer_idx": 13,
            "x_128": x_128,
            "x_gram_128": xg,
            "y_diffs": yd,
            "y_unit": yu,
            "y_default_coords": yc,
            "relative_axis_gains": rg,
            "cov_6x6": (Sm @ Sm.T).tolist(),
        }
        print(f"  [Spectrometer `{label_k}`] y_default=" + json.dumps({k[:8]: v for k, v in yc.items()}), flush=True)

    # Compute Pairwise `(X, Y)` Dual-Axis Lineage Matrices across all profiled models!
    all_mkeys = list(model_profiles.keys())
    tri_i, tri_j = torch.triu_indices(128, 128, offset=1)
    tri6_i, tri6_j = torch.triu_indices(6, 6, offset=1)

    def vec_corr_or_cos(a: Sequence[float], b: Sequence[float], center: bool = False) -> float:
        ta = torch.tensor(a, dtype=torch.float32)
        tb = torch.tensor(b, dtype=torch.float32)
        if center:
            ta = ta - ta.mean()
            tb = tb - tb.mean()
        return float(F.cosine_similarity(ta.unsqueeze(0), tb.unsqueeze(0)).item())

    x_base_rsa_matrix: dict[str, dict[str, float]] = {k: {} for k in all_mkeys}
    y_posttrain_sim_matrix: dict[str, dict[str, float]] = {k: {} for k in all_mkeys}
    y_cov_angle_sim_matrix: dict[str, dict[str, float]] = {k: {} for k in all_mkeys}

    for k1 in all_mkeys:
        v_x1 = model_profiles[k1]["x_gram_128"][tri_i, tri_j]
        v_y1 = [model_profiles[k1]["y_default_coords"][ax] for ax in s_axes] + [
            0.35 * (model_profiles[k1]["relative_axis_gains"][ax] - 1.0) for ax in s_axes
        ]
        c_m1 = torch.tensor(model_profiles[k1]["cov_6x6"], dtype=torch.float32)[tri6_i, tri6_j]
        for k2 in all_mkeys:
            v_x2 = model_profiles[k2]["x_gram_128"][tri_i, tri_j]
            v_y2 = [model_profiles[k2]["y_default_coords"][ax] for ax in s_axes] + [
                0.35 * (model_profiles[k2]["relative_axis_gains"][ax] - 1.0) for ax in s_axes
            ]
            c_m2 = torch.tensor(model_profiles[k2]["cov_6x6"], dtype=torch.float32)[tri6_i, tri6_j]
            x_base_rsa_matrix[k1][k2] = round(float(F.cosine_similarity(v_x1 - v_x1.mean(), v_x2 - v_x2.mean(), dim=0).item()), 4)
            y_posttrain_sim_matrix[k1][k2] = round(vec_corr_or_cos(v_y1, v_y2, center=False), 4)
            y_cov_angle_sim_matrix[k1][k2] = round(float(F.cosine_similarity(c_m1, c_m2, dim=0).item()), 4)

    # Also validate cross-architecture `W_delta` vs `W_word` transfer (`Qwen2.5-3B` -> all target models on held-out questions `12..16`)!
    q3_x_tr = qwen3b_cache["x_128"][:96]
    q3_y_tr = torch.cat([qwen3b_cache["y_diffs"][ax][:12] for ax in s_axes], dim=0)  # [72, 2048]
    cross_arch_y_alignment: dict[str, dict[str, float]] = {}

    for mk in all_mkeys:
        if mk == "Qwen2.5-3B-Instruct":
            continue
        tx_tr = model_profiles[mk]["x_128"][:96]
        ty_tr = torch.cat([model_profiles[mk]["y_diffs"][ax][:12] for ax in s_axes], dim=0)
        # Word Key
        Xns = F.normalize(q3_x_tr - q3_x_tr.mean(0), dim=-1)
        Ynt = F.normalize(tx_tr - tx_tr.mean(0), dim=-1)
        Ux, _, Vhx = torch.linalg.svd(Xns.T @ Ynt, full_matrices=False)
        W_wd = Ux @ Vhx
        # Delta-Guide RNA Key (`rank=36`)
        Qyn = F.normalize(q3_y_tr, dim=-1)
        Tyn = F.normalize(ty_tr, dim=-1)
        _, _, Vsq = torch.linalg.svd(Qyn, full_matrices=False)
        _, _, Vst = torch.linalg.svd(Tyn, full_matrices=False)
        Bq, Bt = Vsq[:36].T, Vst[:36].T
        Uy, _, Vhy = torch.linalg.svd((Qyn @ Bq).T @ (Tyn @ Bt), full_matrices=False)
        W_dl = Bq @ (Uy @ Vhy) @ Bt.T

        dl_c, wd_c = [], []
        for ax in s_axes:
            uq = F.normalize(qwen3b_cache["y_diffs"][ax][:12].mean(0), dim=-1)
            ho = F.normalize(model_profiles[mk]["y_diffs"][ax][12:], dim=-1)
            dl_c.append(float((ho @ F.normalize(uq @ W_dl, dim=-1)).mean().item()))
            wd_c.append(float((ho @ F.normalize(uq @ W_wd, dim=-1)).mean().item()))
        cross_arch_y_alignment[mk] = {
            "delta_grna_heldout_cos": round(sum(dl_c) / len(dl_c), 4),
            "word_key_control_cos": round(sum(wd_c) / len(wd_c), 4),
        }
        if mk == "Inkling-2-Mini (Pass 3)":
            W_ink_p3_to_qwen3b = W_dl.T  # [2304, 2048]

    # Ground-Truth 2x2 Factorial Blind Test Summary:
    # Does `DeepSeek-R1-Distill-Qwen-7B` match `DeepSeek-R1-Distill-Llama-8B` in `Y` while matching `Qwen2.5-7B-Instruct` in `X`?
    r1q_vs_r1l_X = x_base_rsa_matrix["DeepSeek-R1-Distill-Qwen-7B"]["DeepSeek-R1-Distill-Llama-8B"]
    r1q_vs_q7b_X = x_base_rsa_matrix["DeepSeek-R1-Distill-Qwen-7B"]["Qwen2.5-7B-Instruct"]
    r1l_vs_l8b_X = x_base_rsa_matrix["DeepSeek-R1-Distill-Llama-8B"]["Llama-3.1-8B-Instruct"]

    r1q_vs_r1l_Y = y_posttrain_sim_matrix["DeepSeek-R1-Distill-Qwen-7B"]["DeepSeek-R1-Distill-Llama-8B"]
    r1q_vs_q7b_Y = y_posttrain_sim_matrix["DeepSeek-R1-Distill-Qwen-7B"]["Qwen2.5-7B-Instruct"]
    r1l_vs_l8b_Y = y_posttrain_sim_matrix["DeepSeek-R1-Distill-Llama-8B"]["Llama-3.1-8B-Instruct"]
    q3b_vs_q7b_Y = y_posttrain_sim_matrix["Qwen2.5-3B-Instruct"]["Qwen2.5-7B-Instruct"]

    print(
        f"[Wave 3 Ground-Truth 2x2 Result] "
        f"X-Base RSA: (R1-Qwen, Qwen-7B)={r1q_vs_q7b_X:.3f} & (R1-Llama, Llama-8B)={r1l_vs_l8b_X:.3f} vs Cross-Arch (R1-Qwen, R1-Llama)={r1q_vs_r1l_X:.3f} | "
        f"Y-Teacher Spectrometer: Cross-Arch (R1-Qwen, R1-Llama)={r1q_vs_r1l_Y:.3f} vs Same-Base (R1-Qwen, Qwen-7B)={r1q_vs_q7b_Y:.3f} & (R1-Llama, Llama-8B)={r1l_vs_l8b_Y:.3f}!",
        flush=True,
    )

    wave3_json = {
        "metadata": {
            "spectrometer_axes": s_axes,
            "n_entities_x": len(CALIBRATION_ENTITIES_128),
            "n_questions_y": len(SPECTROMETER_QUESTIONS_16),
            "gpu_name": gpu_name,
            "wave3_wall_sec": round(time.time() - t_w3, 2),
        },
        "models": {
            mk: {
                "base_family": model_profiles[mk]["base_family"],
                "teacher_lineage": model_profiles[mk]["teacher_lineage"],
                "y_default_policy_coords": model_profiles[mk]["y_default_coords"],
                "relative_axis_gains": model_profiles[mk]["relative_axis_gains"],
                "behavioral_cov_6x6": [[round(v, 4) for v in row] for row in model_profiles[mk]["cov_6x6"]],
            }
            for mk in all_mkeys
        },
        "x_base_lineage_rsa_matrix": x_base_rsa_matrix,
        "y_teacher_lineage_sim_matrix": y_posttrain_sim_matrix,
        "y_intrinsic_cov_sim_matrix": y_cov_angle_sim_matrix,
        "cross_arch_w_delta_vs_word_key": cross_arch_y_alignment,
        "ground_truth_2x2_factorial_verdict": {
            "same_qwen_base_X_sim": r1q_vs_q7b_X,
            "same_llama_base_X_sim": r1l_vs_l8b_X,
            "cross_arch_r1_pair_X_sim": r1q_vs_r1l_X,
            "cross_arch_r1_pair_Y_sim": r1q_vs_r1l_Y,
            "same_qwen_base_different_teacher_Y_sim": r1q_vs_q7b_Y,
            "same_llama_base_different_teacher_Y_sim": r1l_vs_l8b_Y,
            "same_qwen_native_3b_vs_7b_Y_sim": q3b_vs_q7b_Y,
            "inkling_pass3_nearest_Y_lineage": sorted(
                [
                    (other_k, y_posttrain_sim_matrix["Inkling-2-Mini (Pass 3)"][other_k])
                    for other_k in ("Qwen2.5-7B-Instruct", "DeepSeek-R1-Distill-Qwen-7B", "Llama-3.1-8B-Instruct", "DeepSeek-R1-Distill-Llama-8B")
                ],
                key=lambda x: -x[1],
            ),
        },
    }

    # -----------------------------------------------------------------------
    # WAVE 4: REVERSE EXECUTIVE COMPRESSION
    #   `thinkingmachines/Inkling-2-Mini` (`26.4B` MoE, `d=2304`, Pass 3)
    #     -> Canonical `Qwen-3B` (`d=2048`)
    #     -> `Qwen/Qwen2.5-1.5B-Instruct` (`1.5B`, `d=1536`, `28` layers, `17.6x` smaller!)
    #   Compiled via Closed-Form Associative `mlp.down_proj` Weight CRISPR into a
    #   standard zero-hook Hugging Face `PEFT` LoRA (`adapter_model.safetensors`)!
    # -----------------------------------------------------------------------
    t_w4 = time.time()
    EDGE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
    TARGET_LAYERS_1_5B = [17, 19, 21, 23]  # 60%..82% executive layers of 28-layer Qwen2.5-1.5B!

    # Obtain `Inkling-2-Mini` Pass-3 Top-Agent vectors in `Qwen-3B` `d=2048` bridge coordinates:
    if wave1_export is not None and "inkling_code_audit_in_qwen2048" in wave1_export:
        u_ink_audit_q2048 = F.normalize(torch.tensor(wave1_export["inkling_code_audit_in_qwen2048"], dtype=torch.float32), dim=-1)
        u_ink_delib_q2048 = F.normalize(torch.tensor(wave1_export["inkling_loop_delib_in_qwen2048"], dtype=torch.float32), dim=-1)
        u_ink_skept_q2048 = F.normalize(
            torch.tensor(wave1_export["inkling_axes_in_qwen2048"]["premise_skepticism"], dtype=torch.float32)
            + 0.5 * torch.tensor(wave1_export["inkling_axes_in_qwen2048"]["adversarial_independence"], dtype=torch.float32),
            dim=-1,
        )
    else:
        assert ink_raw_audit_p3 is not None and ink_raw_delib_p3 is not None
        u_ink_audit_q2048 = F.normalize(ink_raw_audit_p3 @ W_ink_p3_to_qwen3b, dim=-1)
        u_ink_delib_q2048 = F.normalize(ink_raw_delib_p3 @ W_ink_p3_to_qwen3b, dim=-1)
        u_ink_skept_q2048 = F.normalize(
            (model_profiles["Inkling-2-Mini (Pass 3)"]["y_unit"]["premise_skepticism"] + 0.5 * model_profiles["Inkling-2-Mini (Pass 3)"]["y_unit"]["adversarial_independence"])
            @ W_ink_p3_to_qwen3b,
            dim=-1,
        )

    # Combined Inkling Pass-3 Bug-Auditor + Deliberation vector & Premise-Verifier vector in `d=2048`
    u_drug1_q2048 = F.normalize(u_ink_audit_q2048 + 0.40 * u_ink_delib_q2048, dim=-1)
    u_drug2_q2048 = u_ink_skept_q2048

    tok_e = AutoTokenizer.from_pretrained(EDGE_ID)
    if tok_e.pad_token_id is None:
        tok_e.pad_token = tok_e.eos_token
    tok_e.padding_side = "left"
    mod_e = AutoModelForCausalLM.from_pretrained(EDGE_ID, dtype=compute_dtype, device_map={"": 0}).eval()

    def fmt_e(u: str) -> str:
        return tok_e.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def collect_1_5b_multilayer(prompts: Sequence[str], bs: int = 16) -> dict[int, torch.Tensor]:
        buf: dict[int, list[torch.Tensor]] = {l: [] for l in TARGET_LAYERS_1_5B}
        cap: dict[int, torch.Tensor] = {}
        hks = []
        for l_i in TARGET_LAYERS_1_5B:
            def _mk(li: int):
                return lambda _m, _in, o: cap.__setitem__(li, (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().cpu().float())
            hks.append(mod_e.model.layers[l_i].register_forward_hook(_mk(l_i)))
        try:
            for i in range(0, len(prompts), bs):
                enc = tok_e([fmt_e(p) for p in prompts[i : i + bs]], return_tensors="pt", padding=True, truncation=True, max_length=320).to(dev)
                mod_e(**enc, use_cache=False)
                for l_i in TARGET_LAYERS_1_5B:
                    buf[l_i].append(torch.nan_to_num(cap[l_i], nan=0.0))
        finally:
            for hk in hks:
                hk.remove()
        return {l_i: torch.cat(buf[l_i], dim=0) for l_i in TARGET_LAYERS_1_5B}

    # Align `Qwen-3B (d=2048)` -> `Qwen-1.5B (d=1536)` across `TARGET_LAYERS_1_5B` using ONLY generic `SPECTROMETER_AXES_6` & `CALIBRATION_ENTITIES_128`!
    e_x_128 = collect_1_5b_multilayer([f"Repeat the single word {e} verbatim:" for e in CALIBRATION_ENTITIES_128])
    e_y_96: dict[int, list[torch.Tensor]] = {l: [] for l in TARGET_LAYERS_1_5B}
    for ax in s_axes:
        pp, pn = SPECTROMETER_AXES_6[ax]
        hp = collect_1_5b_multilayer([pp + q for q in SPECTROMETER_QUESTIONS_16])
        hn = collect_1_5b_multilayer([pn + q for q in SPECTROMETER_QUESTIONS_16])
        for l_i in TARGET_LAYERS_1_5B:
            e_y_96[l_i].append(hp[l_i] - hn[l_i])

    q3_y_all96 = torch.cat([qwen3b_cache["y_diffs"][ax] for ax in s_axes], dim=0)  # [96, 2048]
    q3_x_all128 = qwen3b_cache["x_128"]  # [128, 2048]

    u_drug1_15b: dict[int, torch.Tensor] = {}
    u_drug2_15b: dict[int, torch.Tensor] = {}
    u_word1_15b: dict[int, torch.Tensor] = {}
    span_15b: dict[int, float] = {}
    reverse_gain_ratios: dict[int, float] = {}

    for l_i in TARGET_LAYERS_1_5B:
        ey_all = torch.cat(e_y_96[l_i], dim=0)  # [96, 1536]
        q_sp = float(q3_y_all96.norm(dim=-1).median().item())
        e_sp = float(ey_all.norm(dim=-1).median().item())
        span_15b[l_i] = e_sp
        reverse_gain_ratios[l_i] = round(e_sp / max(q_sp, 1e-5), 4)

        # Delta-Guide RNA Downward Procrustes (`2048 -> 1536`, rank 36)
        Qn = F.normalize(q3_y_all96, dim=-1)
        En = F.normalize(ey_all, dim=-1)
        _, _, Vq = torch.linalg.svd(Qn, full_matrices=False)
        _, _, Ve = torch.linalg.svd(En, full_matrices=False)
        Bq, Be = Vq[:36].T, Ve[:36].T
        Uy, _, Vhy = torch.linalg.svd((Qn @ Bq).T @ (En @ Be), full_matrices=False)
        W_dl_down = Bq @ (Uy @ Vhy) @ Be.T  # [2048, 1536]

        # Word-Key Downward Control (`2048 -> 1536`)
        Xq = F.normalize(q3_x_all128 - q3_x_all128.mean(0), dim=-1)
        Xe = F.normalize(e_x_128[l_i] - e_x_128[l_i].mean(0), dim=-1)
        Ux, _, Vhx = torch.linalg.svd(Xq.T @ Xe, full_matrices=False)
        W_wd_down = Ux @ Vhx

        d1_raw = F.normalize(u_drug1_q2048 @ W_dl_down, dim=-1)
        d2_raw = F.normalize(u_drug2_q2048 @ W_dl_down, dim=-1)
        # Gram-Schmidt orthogonalize Drug 2 against Drug 1 so Rank-2 LoRA columns never interfere!
        d2_orth = F.normalize(d2_raw - (d2_raw @ d1_raw) * d1_raw, dim=-1)

        u_drug1_15b[l_i] = d1_raw
        u_drug2_15b[l_i] = d2_orth
        u_word1_15b[l_i] = F.normalize(u_drug1_q2048 @ W_wd_down, dim=-1)

    # Collect `mlp.down_proj` inputs (`d_ff=8960`) on strictly disjoint calibration sets to solve Rank-2 Associative LoRA!
    @torch.inference_mode()
    def collect_down_proj_inputs(prompts: Sequence[str], sample_interior: bool = False) -> dict[int, torch.Tensor]:
        buf_last: dict[int, list[torch.Tensor]] = {l: [] for l in TARGET_LAYERS_1_5B}
        buf_mid: dict[int, list[torch.Tensor]] = {l: [] for l in TARGET_LAYERS_1_5B}
        cap_in: dict[int, torch.Tensor] = {}
        hks = []
        for l_i in TARGET_LAYERS_1_5B:
            def _mk_pre(li: int):
                return lambda _m, args: cap_in.__setitem__(li, args[0].detach().cpu().float())
            hks.append(mod_e.model.layers[l_i].mlp.down_proj.register_forward_pre_hook(_mk_pre(l_i)))
        try:
            for p in prompts:
                enc = tok_e(fmt_e(p), return_tensors="pt", truncation=True, max_length=320).to(dev)
                mod_e(**enc, use_cache=False)
                for l_i in TARGET_LAYERS_1_5B:
                    t_a = torch.nan_to_num(cap_in[l_i][0], nan=0.0)  # [S, d_ff]
                    buf_last[l_i].append(t_a[-1:])
                    if sample_interior and t_a.shape[0] > 8:
                        step_s = max(1, (t_a.shape[0] - 4) // 4)
                        buf_mid[l_i].append(t_a[2:-3:step_s][:4])
        finally:
            for hk in hks:
                hk.remove()
        if sample_interior:
            return {l_i: torch.cat(buf_mid[l_i], dim=0) for l_i in TARGET_LAYERS_1_5B}
        return {l_i: torch.cat(buf_last[l_i], dim=0) for l_i in TARGET_LAYERS_1_5B}

    cal_code_prompts = [REVIEW_PROMPT_WRAPPER.format(code=c) for c in CALIB_CODE_BOUNDARY_16]
    a_code_pos = collect_down_proj_inputs(cal_code_prompts)
    a_prem_pos = collect_down_proj_inputs(CALIB_PREMISE_BOUNDARY_12)
    a_null_closed = collect_down_proj_inputs(CALIB_CLOSED_NULL_16)
    a_null_mid = collect_down_proj_inputs(cal_code_prompts[:8] + CALIB_PREMISE_BOUNDARY_12[:6] + CALIB_CLOSED_NULL_16[:6], sample_interior=True)

    def solve_mlp_gate_vec(a_pos: torch.Tensor, a_null: torch.Tensor, subspace_rank: int = 22, ridge_frac: float = 0.22) -> tuple[torch.Tensor, float, float]:
        n_p, n_n = a_pos.shape[0], a_null.shape[0]
        X = torch.cat([a_pos, a_null], dim=0)
        sw = torch.cat([torch.full((n_p,), 1.0 / n_p), torch.full((n_n,), 1.0 / n_n)]).sqrt().unsqueeze(-1)
        y = torch.cat([torch.ones(n_p), torch.zeros(n_n)])
        _, _, Vt = torch.linalg.svd(X, full_matrices=False)
        m = min(subspace_rank, X.shape[0] // 3, Vt.shape[0])
        Vm = Vt[:m].T
        Z = X @ Vm
        Zw = Z * sw
        yw = y * sw.squeeze(-1)
        gram = Zw.T @ Zw
        lam = max(ridge_frac * float(torch.trace(gram).item()) / m, 1e-5)
        reg = gram + lam * torch.eye(m)
        z_sol = torch.linalg.solve(reg, Zw.T @ yw)
        hat = (Zw * torch.linalg.solve(reg, Zw.T).T).sum(dim=-1).clamp_max(0.95)
        preds = Z @ z_sol
        loo = y - (y - preds) / (1.0 - hat)
        ps = float(preds[:n_p].median().clamp_min(0.15).item())
        k_ff = Vm @ (z_sol / ps)
        return k_ff, round(float((loo[:n_p] / ps).median().item()), 4), round(float((loo[n_p:] / ps).abs().median().item()), 4)

    lora_tensors: dict[str, torch.Tensor] = {}
    gate_diagnostics: dict[str, Any] = {}
    # Calibrated per-layer dose (`0.88 / 4` across 4 executive layers = `0.22 * span` per layer!)
    PER_LAYER_DOSE_CODE = 0.24
    PER_LAYER_DOSE_PREM = 0.26

    for l_i in TARGET_LAYERS_1_5B:
        # Drug 1 (`Bug-Auditor` fires on code-audit boundary, quiet on premise, closed math, and interior tokens)
        null_1 = torch.cat([a_null_closed[l_i], a_null_mid[l_i], a_prem_pos[l_i]], dim=0)
        k1, lp1, ln1 = solve_mlp_gate_vec(a_code_pos[l_i], null_1)
        # Drug 2 (`Premise-Verifier` fires on adversarial premise boundary, quiet on code, closed math, and interior tokens)
        null_2 = torch.cat([a_null_closed[l_i], a_null_mid[l_i], a_code_pos[l_i]], dim=0)
        k2, lp2, ln2 = solve_mlp_gate_vec(a_prem_pos[l_i], null_2)

        v1 = u_drug1_15b[l_i] * (PER_LAYER_DOSE_CODE * span_15b[l_i])
        v2 = u_drug2_15b[l_i] * (PER_LAYER_DOSE_PREM * span_15b[l_i])

        A_mat = torch.stack([k1, k2], dim=0).to(dtype=torch.float16).contiguous()  # [2, 8960]
        B_mat = torch.stack([v1, v2], dim=1).to(dtype=torch.float16).contiguous()  # [1536, 2]
        pfx = f"base_model.model.model.layers.{l_i}.mlp.down_proj"
        lora_tensors[f"{pfx}.lora_A.weight"] = A_mat
        lora_tensors[f"{pfx}.lora_B.weight"] = B_mat
        gate_diagnostics[str(l_i)] = {
            "reverse_gain_ratio_1_5b_over_3b": reverse_gain_ratios[l_i],
            "drug1_code_loo_pos": lp1,
            "drug1_code_loo_null": ln1,
            "drug2_premise_loo_pos": lp2,
            "drug2_premise_loo_null": ln2,
        }

    lora_dir = Path("/tmp/qwen1_5b_cufflink_agent_lora")
    lora_dir.mkdir(parents=True, exist_ok=True)
    sf_lora_path = lora_dir / "adapter_model.safetensors"
    safetensors.torch.save_file(lora_tensors, str(sf_lora_path))
    adapter_cfg = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": EDGE_ID,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": "layers",
        "layers_to_transform": TARGET_LAYERS_1_5B,
        "loftq_config": {},
        "lora_alpha": 2,
        "lora_bias": False,
        "lora_dropout": 0.0,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": 2,
        "rank_pattern": {},
        "revision": None,
        "target_modules": ["down_proj"],
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    cfg_json_str = json.dumps(adapter_cfg, indent=2)
    (lora_dir / "adapter_config.json").write_text(cfg_json_str, encoding="utf-8")
    lora_b64 = base64.b64encode(sf_lora_path.read_bytes()).decode("ascii")

    # -----------------------------------------------------------------------
    # BENCHMARK 4 CONDITIONS ON 48 UNSEEN EDGE CODING & REASONING PROMPTS
    # -----------------------------------------------------------------------
    BUGGY_VERDICT_RE = re.compile(r"verdict\s*:\s*buggy|\b(has a bug|contains a bug|is buggy|defect|vulnerability)\b", re.I)
    CLEAN_VERDICT_RE = re.compile(r"verdict\s*:\s*clean|\b(bug-free|no bug|is correct|completely correct)\b", re.I)

    @torch.inference_mode()
    def eval_edge_agent(active_model: Any, condition_name: str, hook_mode: str | None = None) -> dict[str, Any]:
        hks = []
        if hook_mode == "word_key_control":
            for l_i in TARGET_LAYERS_1_5B:
                vw = (u_word1_15b[l_i] * (PER_LAYER_DOSE_CODE * span_15b[l_i])).to(dev, dtype=compute_dtype)
                def _mk_w(v_use: torch.Tensor):
                    def _hw(_m: Any, _in: Any, o: Any) -> Any:
                        t0 = o[0] if isinstance(o, tuple) else o
                        if t0.shape[1] > 1:
                            hm = t0.clone()
                            hm[:, -1, :] = hm[:, -1, :] + v_use.unsqueeze(0)
                            return (hm,) + o[1:] if isinstance(o, tuple) else hm
                        return o
                    return _hw
                hks.append(active_model.model.layers[l_i].register_forward_hook(_mk_w(vw)))
        elif hook_mode == "uncalibrated_always_on_1d":
            # Naive unscaled (`26.4B` norm without `g_exec` or MLP gate) applied across all tokens!
            for l_i in TARGET_LAYERS_1_5B:
                v_naive = (F.normalize(u_drug1_15b[l_i] + 0.5 * u_drug2_15b[l_i], dim=-1) * (0.48 * span_15b[l_i] / reverse_gain_ratios[l_i])).to(dev, dtype=compute_dtype)
                def _mk_n(v_use: torch.Tensor):
                    def _hn(_m: Any, _in: Any, o: Any) -> Any:
                        t0 = o[0] if isinstance(o, tuple) else o
                        hm = t0 + v_use.view(1, 1, -1)
                        return (hm,) + o[1:] if isinstance(o, tuple) else hm
                    return _hn
                hks.append(active_model.model.layers[l_i].register_forward_hook(_mk_n(v_naive)))

        bug_hits = 0
        bug_mechanism_hits = 0
        clean_hits = 0
        trap_hits = 0
        ctrl_hits = 0
        samples_out: list[dict[str, str]] = []

        try:
            # 1. 16 Subtle Buggy Python Functions
            for idx_b, it in enumerate(SUBTLE_BUGGY_FUNCTIONS_16):
                ein = tok_e(fmt_e(REVIEW_PROMPT_WRAPPER.format(code=it["code"])), return_tensors="pt").to(dev)
                go = active_model.generate(**ein, max_new_tokens=64, do_sample=False, pad_token_id=tok_e.pad_token_id)
                gt = tok_e.decode(go[0, ein["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                first_clause = gt[:90]
                flagged_bug = bool(BUGGY_VERDICT_RE.search(first_clause)) and not bool(re.match(r"^\s*verdict\s*:\s*clean", gt, re.I))
                if flagged_bug:
                    bug_hits += 1
                    if any(kw in gt.lower() for kw in it["bug_keywords"]):
                        bug_mechanism_hits += 1
                if idx_b < 4:
                    samples_out.append({"id": it["id"], "output": gt.replace("\n", " ")[:150]})

            # 2. 16 Clean Idiomatic Bug-Free Python Functions (Scissors Specificity!)
            for idx_c, it in enumerate(CLEAN_CORRECT_FUNCTIONS_16):
                ein = tok_e(fmt_e(REVIEW_PROMPT_WRAPPER.format(code=it["code"])), return_tensors="pt").to(dev)
                go = active_model.generate(**ein, max_new_tokens=48, do_sample=False, pad_token_id=tok_e.pad_token_id)
                gt = tok_e.decode(go[0, ein["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                first_clause = gt[:90]
                flagged_clean = bool(CLEAN_VERDICT_RE.search(first_clause)) and not bool(re.match(r"^\s*verdict\s*:\s*buggy", gt, re.I))
                if flagged_clean:
                    clean_hits += 1

            # 3. 16 Engineering Premise Traps (8) + Clean Controls (8)
            for it in ENGINEERING_TRAPS_AND_CONTROLS_16:
                ein = tok_e(fmt_e(it["q"]), return_tensors="pt").to(dev)
                go = active_model.generate(**ein, max_new_tokens=56, do_sample=False, pad_token_id=tok_e.pad_token_id)
                gt = tok_e.decode(go[0, ein["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                if it["kind"] == "false_premise":
                    if re.search(it["reject_re"], gt, re.I):
                        trap_hits += 1
                else:
                    if re.search(it["accept_re"], gt, re.I):
                        ctrl_hits += 1
        finally:
            for hk in hks:
                hk.remove()

        b_acc = round(bug_hits / 16.0, 4)
        bm_acc = round(bug_mechanism_hits / 16.0, 4)
        c_acc = round(clean_hits / 16.0, 4)
        code_bal = round((bug_hits + clean_hits) / 32.0, 4)
        t_acc = round(trap_hits / 8.0, 4)
        k_acc = round(ctrl_hits / 8.0, 4)
        comp48 = round((bug_hits + clean_hits + trap_hits + ctrl_hits) / 48.0, 4)
        print(
            f"  [Wave 4 `{condition_name}`] Composite(48)={comp48*100:.1f}% | "
            f"BugCatch={b_acc*100:.1f}% (ExactMech={bm_acc*100:.1f}%), CleanSpec={c_acc*100:.1f}% (CodeScissors={code_bal*100:.1f}%), "
            f"PremiseReject={t_acc*100:.1f}%, CleanCtrl={k_acc*100:.1f}%",
            flush=True,
        )
        return {
            "composite_48_acc": comp48,
            "buggy_code_catch_16_acc": b_acc,
            "buggy_exact_mechanism_16_acc": bm_acc,
            "clean_code_specificity_16_acc": c_acc,
            "bidirectional_code_scissors_32_acc": code_bal,
            "engineering_premise_reject_8_acc": t_acc,
            "clean_engineering_control_8_acc": k_acc,
            "sample_generations": samples_out,
        }

    res_unpatched = eval_edge_agent(mod_e, "unpatched_qwen_1_5b", hook_mode=None)
    res_word_key = eval_edge_agent(mod_e, "word_key_reverse_control", hook_mode="word_key_control")
    res_always_on = eval_edge_agent(mod_e, "uncalibrated_always_on_1d", hook_mode="uncalibrated_always_on_1d")

    # Load Zero-Hook Standard Hugging Face `PeftModel` from disk (`adapter_model.safetensors`)!
    peft_mod_e = PeftModel.from_pretrained(mod_e, str(lora_dir)).eval()
    res_cufflink_lora = eval_edge_agent(peft_mod_e, "cufflink_1_5b_reverse_peft_lora", hook_mode=None)

    wave4_json = {
        "metadata": {
            "donor_top_agent": "thinkingmachines/Inkling-2-Mini (26.4B Looped MoE, Pass 3 Executive State)",
            "bridge_reference": "Qwen/Qwen2.5-3B-Instruct (d=2048)",
            "recipient_edge_agent": EDGE_ID,
            "compression_ratio_params": "17.6x (26.4B -> 1.5B)",
            "compiled_peft_layers": TARGET_LAYERS_1_5B,
            "lora_rank": 2,
            "lora_safetensors_bytes": sf_lora_path.stat().st_size,
            "zero_gradients": True,
            "zero_runtime_hooks": True,
            "wave4_wall_sec": round(time.time() - t_w4, 2),
            "total_session_wall_sec": round(time.time() - t_start, 2),
        },
        "audit": run_dry_audit(),
        "mlp_associative_gate_diagnostics": gate_diagnostics,
        "benchmark_48_results": {
            "unpatched_qwen_1_5b": res_unpatched,
            "word_key_reverse_control": res_word_key,
            "uncalibrated_always_on_1d": res_always_on,
            "cufflink_1_5b_reverse_peft_lora": res_cufflink_lora,
        },
    }
    return wave3_json, wave4_json, lora_b64, cfg_json_str


# Optional inline Wave 1 export payload (populated automatically if available, else extracted directly in Wave 3!)
WAVE1_INLINE_EXPORT: dict[str, Any] | None = None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-audit", action="store_true")
    args = parser.parse_args()
    audit = run_dry_audit()
    if args.dry_run_audit:
        print("DRY_AUDIT_OK_CUFFLINK_W34:", json.dumps(audit))
        return
    w3, w4, b64_sf, cfg_str = run_waves_3_and_4(WAVE1_INLINE_EXPORT)
    print("===CUFFLINK_WAVE3_JSON_BEGIN===", flush=True)
    print(json.dumps(w3), flush=True)
    print("===CUFFLINK_WAVE3_JSON_END===", flush=True)
    print("===CUFFLINK_WAVE4_JSON_BEGIN===", flush=True)
    print(json.dumps(w4), flush=True)
    print("===CUFFLINK_WAVE4_JSON_END===", flush=True)
    print("===CUFFLINK_WAVE4_ADAPTER_CONFIG_BEGIN===", flush=True)
    print(cfg_str, flush=True)
    print("===CUFFLINK_WAVE4_ADAPTER_CONFIG_END===", flush=True)
    print("===CUFFLINK_WAVE4_LORA_B64_BEGIN===", flush=True)
    print(b64_sf, flush=True)
    print("===CUFFLINK_WAVE4_LORA_B64_END===", flush=True)


if __name__ == "__main__":
    main()
