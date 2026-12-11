# Benchmarks

Four Vietnamese retrieval benchmarks introduced in the paper, plus the public passage-retrieval guard. Every benchmark is
scored by the rank of the correct candidate; `eg3/evaluate.py` implements the scoring and `eg3/compare.py` the paired
comparison.

| benchmark | task | queries | candidates per query | metric | released here | license |
|---|---|---|---|---|---|---|
| **ViDx-ret** | case vignette → diagnosis | dev 369 · test 393 | all diagnosis cards of the source (49–427) | macro MRR over 4 sources | DDXPlus part in full; identifiers, gold labels, options, line alignments and build script for the other three sources | DDXPlus part CC BY 4.0 |
| **DDXPlus-Vi** | patient answers → pathology | dev 489 · test 1,986 · Test-2 1,972 · Test-3 1,957 | the patient's differential list (5–31, median 10) | MRR | in full | CC BY 4.0 |
| **ViMedAQA-Aspect** | question → passage of the right aspect, one entity | dev 2,208 · test 2,208 | all passages sharing the question's keyword (median 10) | hit@1 | identifiers, aspect groups and build script | see the ViMedAQA dataset card |
| **ViDisAspect** | disease + aspect question → article section | dev 231 · test 232 | 11–15 sections (same article, or same block of similar diseases) | hit@1, row / column errors | in full | CC BY-SA 4.0 |
| ViMedAQA passage retrieval | question → passage, full corpus | dev (validation) · test | 17,956 passages | nDCG@10 | loaded from the Hub by `eg3/evaluate.py` | see the ViMedAQA dataset card |

Random baselines: DDXPlus-Vi MRR 0.304 (test), 0.306 (Test-2), 0.300 (Test-3); ViMedAQA-Aspect hit@1 0.105; ViDisAspect
hit@1 0.083.

**Test splits.** In the paper every test split was frozen before the models it evaluates were trained and was scored once.
Do not train or tune on them; select configurations on the dev splits. Word 8-gram overlap between the training data of
the paper and the queries is at most 4.8 % for DDXPlus-Vi and 20.0 % for ViDisAspect (shared template phrasing).

## ViDx-ret

Case-to-diagnosis retrieval from four public English datasets: dermatology vignettes from iCraft-MD (via MediQ), MedQA items
whose question asks for the most likely diagnosis (via MediQ), DDXPlus synthetic patients (6 per pathology) and AgentClinic-MedQA
structured cases with the answer fields removed. Every case line was translated into Vietnamese by a local LLM
(`prompts/translation.txt`). Lines whose English version contains the gold diagnosis are removed, as are the field prefixes
`Patient_Actor >`, `Physical_Examination_Findings >` and `Test_Results >`. The candidates of a query are all answers of its
source (iCraft-MD 398 · MedQA 427 · DDXPlus 49 · AgentClinic 180 cards), each card reading "Vietnamese name (English name)".
The headline metric is the unweighted mean of the four per-source MRRs. Cases are split 50/50 into dev and test by a hash of
the case id.

| file | content |
|---|---|
| `vidx_ret/ddxplus.jsonl` | the DDXPlus part in full: `cid`, `split`, `q` (Vietnamese query), `gold` (English pathology name, the card id) |
| `vidx_ret/manifest.jsonl` | one row per case of the other sources: `cid` (case id in the upstream file), `src`, `split`, `gold`, `opts` (answer options), `n_lines` (case lines), `kept_lines` (indices of the lines kept in the query) |
| `vidx_ret/pools.json` | candidate card ids (English names) per source |
| `vidx_ret/build.py` | rebuilds queries and cards from the upstream files and a translation |

Rebuilding the full benchmark:

```bash
# upstream data: https://github.com/stellalisy/mediQ (data/) and https://github.com/SamuelSchmidgall/AgentClinic
python benchmarks/vidx_ret/build.py extract --mediq-dir mediQ/data \
    --agentclinic AgentClinic/agentclinic_medqa_extended.jsonl --out work/vidx
# translate work/vidx/to_translate.jsonl with prompts/translation.txt into work/vidx/translated.jsonl ({"key", "lines"} rows)
python benchmarks/vidx_ret/build.py assemble --work work/vidx --translations work/vidx/translated.jsonl \
    --names agentclinic_names.json --out benchmarks/vidx_ret/built
```

`extract` checks every manifest row against the upstream files (line count, gold label, options). For iCraft-MD and MedQA,
the Vietnamese name on a card is the most frequent translation of that option across cases. AgentClinic answers are free
text without options, so their Vietnamese card names come from a JSON map `{English name: Vietnamese name}` (`--names`); a
card without an entry shows the English name only. A rebuild with a new translation is comparable to, but not
word-for-word identical with, the benchmark of the paper; scores on the DDXPlus part are exact. Without `built/`,
`eg3/evaluate.py --benchmark vidx-ret` scores the DDXPlus part only.

## DDXPlus-Vi

DDXPlus test patients that are not in ViDx-ret and whose differential list has at least five pathologies (46 pathologies,
hash-stratified). A query is rendered without any model call: one line for age and sex, then one
"question: answer" line per evidence (the initial evidence first), with every English string replaced through a fixed
glossary. Lines that name the gold pathology are removed. The candidates are the patient's own differential list, so every
distractor is a plausible alternative. Test-2 (45 pathologies) and Test-3 (44 pathologies) are further disjoint splits frozen
later in the study.

| file | content |
|---|---|
| `ddxplus_vi/{dev,test,test2,test3}.jsonl` | `cid` (`ddx:<row>` of `release_test_patients`), `q`, `gold`, `cands` (card ids) |
| `ddxplus_vi/cards.jsonl` | 49 pathology cards: `id` (English name), `text` ("Vietnamese name (English name)") |
| `ddxplus_vi/glossary_vi.json` | English → Vietnamese map for every evidence question, value and pathology string used |
| `ddxplus_vi/build.py` | renders patients from the English release and verifies every released query |

```bash
# DDXPlus release: https://doi.org/10.6084/m9.figshare.22687585 (release_test_patients.zip, release_evidences.json)
python benchmarks/ddxplus_vi/build.py --ddxplus-dir /path/to/ddxplus        # prints OK when every query is reproduced
```

The DDXPlus cards are shared with ViDx-ret.

## ViMedAQA-Aspect

ViMedAQA pairs each question with one passage, a section of a health article about a keyword (disease, drug, herb or body
part). ViMedAQA-Aspect regroups it: the candidates of a question are all distinct passages (over the train, validation and test
splits) that share its keyword, so all candidates concern the same entity and only the aspect separates them. Questions with
fewer than three candidates are excluded (1,268 keywords). Passages are encoded without their titles, which name the aspect.
The dev split uses the ViMedAQA validation questions and the test split its test questions.

| file | content |
|---|---|
| `vimedaqa_aspect/{dev,test}.jsonl` | `qid` (ViMedAQA `question_idx`), `aspect` (aspect group derived by rules from the gold section title, e.g. `dosage`, `etiology_risk`, `other`), `gold` and `cands` (passage ids: first 16 hex digits of SHA-256 of the stripped passage) |
| `vimedaqa_aspect/build.py` | downloads ViMedAQA (`tmnam20/ViMedAQA`, configuration `all`) and restores the text into `built/` |

```bash
python benchmarks/vimedaqa_aspect/build.py            # writes benchmarks/vimedaqa_aspect/built/{dev,test,docs}.jsonl
```

The script checks that every identifier resolves and that each candidate list equals the passages of the question's keyword.

## ViDisAspect

Vietnamese Wikipedia articles on 119 diseases, split by article into dev and test. Section headings are mapped to
illness-script blocks by rules. A query is a template question naming the disease and one block. The candidates are the
article's other sections (choosing one is a *row* error: right disease, wrong aspect) and the same block of the eight
diseases with the most similar names (a *column* error). A section is stored as passages of at most 1,500 characters; its score
is the maximum over its passages.

| file | content |
|---|---|
| `vidisaspect/queries.jsonl` | `qid`, `aid` (article id), `split`, `block`, `name` (disease), `q`, `gold`, `cands` (`id`, `role` ∈ gold / row / col) |
| `vidisaspect/cards.jsonl` | one row per section: `id`, `aid`, `block`, `article` (title), `headings`, `passages` |
| `vidisaspect/ATTRIBUTION.tsv` | article id, title and URL of every source article |

## Upstream sources

`SOURCES.json` lists the SHA-256 of the upstream files used in the paper.

| source | reference | license |
|---|---|---|
| DDXPlus | Fansi Tchango et al., NeurIPS 2022 Datasets and Benchmarks; https://doi.org/10.6084/m9.figshare.22687585 | CC BY 4.0 |
| MediQ (iCraft-MD and MedQA items) | Li et al., NeurIPS 2024; https://github.com/stellalisy/mediQ. Items originate from CRAFT-MD (Johri et al., Nature Medicine 2025) and MedQA (Jin et al., Applied Sciences 2021) | CC BY 4.0 |
| AgentClinic-MedQA | Schmidgall et al., arXiv:2405.07960, 2024; https://github.com/SamuelSchmidgall/AgentClinic | MIT |
| ViMedAQA | Tran et al., ACL 2024 SRW; https://huggingface.co/datasets/tmnam20/ViMedAQA | see dataset card |
| Vietnamese Wikipedia | https://vi.wikipedia.org (text retrieved October 2026) | CC BY-SA 4.0 |

## Licenses of the released files

* `ddxplus_vi/` and `vidx_ret/ddxplus.jsonl` are derived from DDXPlus and are distributed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: patients rendered as Vietnamese text through a
  translated glossary, gold-naming lines removed, patients selected and split as described above.
* `vidisaspect/` contains text from Vietnamese Wikipedia and is distributed under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: articles split into sections, section headings
  mapped to aspect blocks, template queries added. The authors of each article are listed in its history at the URL given in
  `ATTRIBUTION.tsv`.
* `vidx_ret/manifest.jsonl`, `vidx_ret/pools.json` and `vimedaqa_aspect/*.jsonl` hold identifiers, labels and alignments
  only; the text remains with the upstream datasets and their licenses.
