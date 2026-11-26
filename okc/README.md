# OKC archive — how we competed (Nov 2026)

## 🧭 Canonical project context

| | |
| :--- | :--- |
| **This repo** | Custom CUDA kernel research for Pascal sm_61 from the Muse Spark Open Kernel Challenge. |
| **Canonical package** | Three deployed models: Quillan-Ronin Flagship (~1B), Quillan-Ronin-Mini (~0.8B) and Quillan-Dragon (~1B). The ONI Python sources are implementation/training only. |
| **Donor design** | Flagship and Mini: Qwen 0.6B + Llama ~1B + BitNet 2B-4T + Falcon3 ~1B **as a group** (cross-match fix in progress). Dragon: Falcon3 with an Ollama system message running Quillan's system prompt. |
| **Reading the scores** | The 95–100% table in the root README is **Track A** — the Quillan harness on a third-party frontier base, not a Quillan checkpoint. Hard-exam cells are pending re-test; ARC-AGI-3 public ~99s, private pending. |
| **Historical framing** | Edo period, rōnin and bushidō are real Japanese history and ethics — not roleplay, game mechanics, or fantasy lore. |
| **Canonical docs** | [Root README](https://github.com/leeex1/Quillan-Ronin#readme) · [Fleet model cards](https://github.com/leeex1/Quillan-Ronin/blob/main/docs/MODEL_CARDS.md) |

<!-- QUILLAN-DOCS-PROVENANCE:BEGIN -->
<details>
<summary><b>📌 Quillan documentation provenance</b> — expand for canonical sources</summary>

> **Documentation provenance.** This repo/doc is part of the Quillan-Ronin ecosystem (CrashOverrideX / `leeex1`). Canonical sources live in the root repository: `README.md` (**READ FIRST** — Track A harness-on-frontier vs. Track B native WSP models vs. Track B′ custom Mini) and `docs/MODEL_CARDS.md` (fleet identity, verified facts, open gaps). The large 95–100% benchmark table in the root README is a **harness-on-frontier** result, not a score of any Quillan-owned checkpoint. Creator artifacts (books, music, game demo) have primary-source links in the root README's **Creator and verifiable artifacts** section.  Four-donor design: Flagship and Mini receive all four donors (Qwen ~0.6B + Llama ~1B + BitNet 2B-4T + Falcon3 ~1B) **as a group**; Dragon is Falcon3 with an Ollama system message running Quillan's system prompt. Cross-match fix in progress.  The canonical package is the three deployed models — Quillan-Ronin Flagship (~1B), Quillan-Ronin-Mini (~0.8B) and Quillan-Dragon (~1B); the ONI Python sources are the implementation/training package, not the shipped product. Canonical official links (site, social, repos, Ollama, HF, Grokipedia, NotebookLM, DeepWiki, Genius, YouTube/Suno) are in the root README's **Official links** directory. Historical framing is real Japanese history (Edo period, rōnin, bushidō) used as an ethical reference frame — not roleplay, game mechanics, or fantasy lore.

</details>

<!-- QUILLAN-DOCS-PROVENANCE:END -->

86 submissions across all 5 problems. This folder holds the **workflow representatives**, not
all 300 one-off variant scripts (those were parameter-sweep exhaust — see the learnings doc
for why that approach plateaued).

## `automation/`
| File | What it shows |
|------|---------------|
| `submit_driver.py` | The working submit loop: copy → `okc submit --no-wait --json` → parse job_id |
| `check_limits.py` | Daily scored-run usage per problem (20/day, resets 00:00 UTC) — check before burning runs |
| `poll_leaderboards.sh` | One-shot standings dump for all 5 boards |
| `modify_example.py` | The sed-replace pattern for parameter variants (verify hash!), with the PowerShell/WSL quoting fix (`/mnt/c/...`) |

## `baseline/`
The 5 vjeux canonical kernels we started from (`muse_*_vjeux.py`) — one per problem, verbatim.

## The workflow (condensed)
1. `okc leaderboard <problem>` → record leader speedup
2. Copy baseline → edit ONE parameter → hash-check the diff
3. `okc submit <problem> <file> --no-wait --json` → record job_id
4. `okc jobs` → wait for `passed` + time → compare
5. Repeat within the 20/day budget; batch near the 00:00 UTC reset

Final standings: #261 / #277 / #358 / #437 / #482. Full postmortem: `../guides/okc-contest-learnings.md`.
