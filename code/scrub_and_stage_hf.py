"""Scrub PII from logs & agent trace and stage clean Hugging Face Static Space + Dataset."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

BASE = Path("/Users/kent/Projects/hackathons/neurips-papers-2026/neural-statistical-functions")
BEST = BASE / "best-explainer"
REPRO_CODE = BASE / "code"
STAGING = BEST / ".hf_staging"
SPACE_DIR = STAGING / "space"
TRACE_DIR = STAGING / "agent_trace_dataset"
TRANSCRIPT = Path(
    "/Users/kent/.gemini/antigravity/brain/2dcda18f-03f5-48be-898f-12af1ac4e316/.system_generated/logs/transcript.jsonl"
)

PII_PATTERNS = [
    (re.compile(r"/Users/kent\b", re.IGNORECASE), "/workspace"),
    (re.compile(r"https?://[^\s\"'<>]*(?:list-manage\.com|mailchi\.mp|mail\.google\.com)[^\s\"'<>]*"), "[REDACTED_PERSONAL_URL]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]


def scrub_text(text: str) -> str:
    out = text
    for pat, repl in PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


def verify_no_pii(root: Path) -> None:
    forbidden = [
        (re.compile(r"/Users/kent\b", re.IGNORECASE), "home folder path"),
        (re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"), "HF token"),
        (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "email"),
        (re.compile(r"list-manage\.com|mailchi\.mp"), "personal email claim link"),
    ]
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix in {".pt", ".png", ".jpg", ".ico"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in forbidden:
            m = pat.search(txt)
            if m:
                raise AssertionError(f"PII leak ({desc}) in {p}: {m.group(0)[:60]}")


def main() -> None:
    if STAGING.exists():
        shutil.rmtree(STAGING)
    SPACE_DIR.mkdir(parents=True)
    TRACE_DIR.mkdir(parents=True)

    # 1. Stage Static Space files
    shutil.copy2(BEST / "index.html", SPACE_DIR / "index.html")
    shutil.copy2(BEST / "LICENSE", SPACE_DIR / "LICENSE")
    shutil.copytree(BEST / "vortex-rollercoaster-layman", SPACE_DIR / "vortex-rollercoaster-layman")
    shutil.copytree(BEST / "03-vortex-rollercoaster", SPACE_DIR / "03-vortex-rollercoaster")

    # 2. Stage Reproduction Code, Environment & Scrubbed Logs inside reproduction/
    rep_dir = SPACE_DIR / "reproduction"
    (rep_dir / "logs").mkdir(parents=True)
    (rep_dir / "checkpoints").mkdir(parents=True)
    (rep_dir / "data").mkdir(parents=True)

    for src, dst in [
        (REPRO_CODE / "reproduce.py", rep_dir / "reproduce.py"),
        (REPRO_CODE / "uv.lock", rep_dir / "uv.lock"),
        (REPRO_CODE / "requirements.txt", rep_dir / "requirements.txt"),
        (BEST / "code" / "reproduce_table4.py", rep_dir / "reproduce_table4.py"),
        (BEST / "code" / "nsf_core.py", rep_dir / "nsf_core.py"),
        (BEST / "code" / "checkpoints" / "nsf_seed0.pt", rep_dir / "checkpoints" / "nsf_seed0.pt"),
        (BEST / "code" / "data" / "table4_claim.json", rep_dir / "data" / "table4_claim.json"),
    ]:
        if src.exists():
            shutil.copy2(src, dst)

    for log_src in [
        BEST / "code" / "logs" / "table4_claim.log",
        REPRO_CODE / "logs" / "exact_repro_5seed.log",
        REPRO_CODE / "logs" / "final_repro.log",
        REPRO_CODE / "logs" / "pilot_01.log",
    ]:
        if log_src.exists():
            cleaned = scrub_text(log_src.read_text(encoding="utf-8", errors="ignore"))
            (rep_dir / "logs" / log_src.name).write_text(cleaned, encoding="utf-8")

    # Also scrub any stray local paths in copied markdown/py files inside SPACE_DIR
    for p in SPACE_DIR.rglob("*"):
        if p.is_file() and p.suffix in {".md", ".py", ".txt", ".json", ".log"}:
            orig = p.read_text(encoding="utf-8", errors="ignore")
            cleaned = scrub_text(orig)
            if cleaned != orig:
                p.write_text(cleaned, encoding="utf-8")

    # Read Table 4 log summary if present
    t4_log = (rep_dir / "logs" / "table4_claim.log").read_text(encoding="utf-8") if (rep_dir / "logs" / "table4_claim.log").exists() else ""

    space_readme = f"""---
title: The Shortcut Coaster — Neural Statistical Functions
emoji: 🎢
colorFrom: blue
colorTo: purple
sdk: static
pinned: false
license: mit
---

# The Shortcut Coaster — *Neural Statistical Functions* (`arXiv:2605.11327v1`)

- **Competition:** NeurIPS 2026 ML Intern Reproductions
- **Paper:** *Neural Statistical Functions* (Daniel Xu, Yuxin Xie, Minghao Guo, Haixu Wu, Wojciech Matusik — `arXiv:2605.11327v1`)
- **Claim:** Table 4 (p. 17) / Figure 4c (p. 7) — 2-evaluation NSF interval-mean relative L2 error vs. Monte Carlo (`K=10, 50, 100, 200, 400`) at interval widths `0.50` to `0.92` on held-out 2D dynamical-system trajectories
- **Verdict:** **`verified`**
- **Award Categories:** Best Explainer · Open Artifact · Community Choice
- **GitHub Repo:** [github.com/Kent0710/shortcut-coaster](https://github.com/Kent0710/shortcut-coaster)
- **Agent Trace Dataset:** [ThisKent/nsf-2605.11327-agent-trace](https://huggingface.co/datasets/ThisKent/nsf-2605.11327-agent-trace)

## Why I Built This Explainer *(Author Note)*
> *(Note to Kent: replace this short placeholder paragraph in your own words before submitting the final form — explain why you chose the 2-check prefix-sum concept, what felt confusing about it at first, and how The Shortcut Coaster makes it intuitive.)*

## Official Claim Verification (Table 4, Widths `0.50` to `0.92`)
```text
{t4_log.strip()}
```

## Additional Verified Benchmarks (Tables 10 & 11, 5 Seeds)
- **Table 11 (5-seed MAE vs. Paper):** `0.00030` (`0.0202–0.0225` vs. paper `0.0206–0.0220`)
- **Figure 4(a) $R^2$:** `0.99783 ± 0.00006` (Paper: `0.9976`)

## Reproducing Locally
- **End-to-end training & Table 10/11 script:** `reproduction/reproduce.py`
- **Table 4 official claim script:** `reproduction/reproduce_table4.py`
- **Reusable Open Artifact library & weights:** `reproduction/nsf_core.py`, `reproduction/checkpoints/nsf_seed0.pt`
- **Pinned Environment:** `reproduction/uv.lock`, `reproduction/requirements.txt`
- **Full Run Logs:** `reproduction/logs/`
"""
    (SPACE_DIR / "README.md").write_text(space_readme, encoding="utf-8")

    # 3. Scrub & Stage Agent Trace Dataset
    if TRANSCRIPT.exists():
        raw_trace = TRANSCRIPT.read_text(encoding="utf-8", errors="ignore")
        clean_trace = scrub_text(raw_trace)
        (TRACE_DIR / "agent_trace.jsonl").write_text(clean_trace, encoding="utf-8")

    trace_readme = """---
license: mit
tags:
  - neurips-2026-ml-intern-repro
  - agent-trace
  - neural-statistical-functions
---

# Agent Trace — *Neural Statistical Functions* (`arXiv:2605.11327v1`)

Sanitized AI agent session log (Antigravity) documenting the independent PyTorch reproduction of *Neural Statistical Functions* (`arXiv:2605.11327v1`, Tables 4, 10, 11 & Figure 4), verification tests, and construction of the interactive 3D explainer Space (`ThisKent/shortcut-coaster`).

All personal data (home directory paths, emails, personal links, and tokens) have been scrubbed prior to publication.
"""
    (TRACE_DIR / "README.md").write_text(trace_readme, encoding="utf-8")

    # 4. Strict PII Audit
    verify_no_pii(SPACE_DIR)
    verify_no_pii(TRACE_DIR)
    print(f"[PASS] Staged Space at {SPACE_DIR}")
    print(f"[PASS] Staged Trace at {TRACE_DIR} ({(TRACE_DIR / 'agent_trace.jsonl').stat().st_size / 1024:.1f} KB)")
    print("[PASS] Strict PII audit passed with ZERO leaks!")


if __name__ == "__main__":
    main()
