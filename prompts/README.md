# Prompts

These are the exact prompt templates used to build the training data and the translated benchmarks. They are written in Vietnamese
because the source text and the requested outputs are Vietnamese. Templates use Python `str.format` syntax: `{name}` is a
placeholder and `{{` / `}}` are literal braces. In the Vietnamese text, the symbol `⛔` marks a prohibition ("do not").

All generation ran on locally hosted open-weight models served by vLLM. Every call is a single user message, decoded at
temperature 0, with the output constrained to the JSON schema listed below (structured outputs). For Qwen3.8-27B the chat
template is called with `enable_thinking: false`. Outputs that fail to parse, exceed the token budget or fall outside a closed
list are dropped and counted; they are never repaired or clamped.

| file | step (paper section) | model | placeholders | output schema | max new tokens |
|---|---|---|---|---|---:|
| `aspect_labeling.txt` | aspect label of each knowledge object (§3.2) | Gemma 4 26B | `heading`, `entity`, `text`, `defs` | `{"axis": int 0–25}` | 32 |
| `aspect_questions.txt` | question → fact pairs (§4.1, T2g) | Gemma 4 26B | `entity`, `text` | `{"patient": str, "info": str, "axis": int 0–12}` | 400 |
| `patient_narratives.txt` | narrative → disease pairs (§4.1, T6; also KO+Dx) | Gemma 4 26B (KO), Qwen3.8-27B (KO+Dx) | `entity`, `text` | `{"narratives": [str, …]}` (≤ 3) | 700 |
| `baseline_questions.txt` | same-corpus baseline questions (§4.3) | Gemma 4 26B | `kind`, `text` | `{"patient": str, "info": str}` | 400 |
| `case_vignettes.txt` | case vignette → disease pairs (§6.4, KO+Dx) | Qwen3.8-27B | `entity`, `text` | `{"cases": [str, …]}` (≤ 3) | 1,100 |
| `risk_factor_quotes.txt` | quoted risk-factor findings (§6.4, KO+Dx) | Qwen3.8-27B | `entity`, `text` | `{"risk_factors": [str, …]}` (≤ 12) | 400 |
| `translation.txt` | case and glossary translation for ViDx-ret (§5.1) and DDXPlus-Vi (§5.3) | Qwen3.8-27B | `n`, `body` | `{"lines": [str] × n}` (exactly `n`) | min(4000, 300 + chars / 1.2) |

Notes on individual steps:

* **Aspect labeling.** `defs` is the numbered list returned by `eg3.aspects.definitions()` (24 fine aspects plus `management`);
  the prompt appends option 0, "none of the above", so the closed list has 26 options. `heading` is the object's section
  path, given as context only; the decision is made on content. The answer is mapped with `eg3.aspects.parse_label`.
* **Aspect questions.** Run on knowledge objects of the training entities. The model writes one patient-voice question and one lookup question
  whose answer is in the object. The 12-way `axis` field is an auxiliary coarse label; the training aspect of a pair is the
  object's fine aspect from the labeling step.
* **Narratives.** Built from an entity's symptom-type objects; the narrative must not name the disease. The positive of the
  pair is the entity card (name and definition).
* **Baseline questions.** `kind` is the constant string `tiếng Việt` for every passage. Leading or trailing references such as
  "theo đoạn văn" ("according to the passage") are stripped by fixed rules, and refusals are removed and counted. A
  question is kept only if a cross-encoder (bge-reranker-v2-m3) ranks its source passage first among passages retrieved
  from the same corpus.
* **Translation.** `body` is the case (or a block of up to 40 glossary strings), one numbered line per source line. Every digit
  sequence of a source line must appear in its translation; items failing this check are retried once and dropped in both
  languages if they still fail.
