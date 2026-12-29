# StudySearch RAG evaluation: before and after

Baseline = the shipped commit `2e39164` (checked out unmodified in a scratch directory). Final = branch `feature/rag-e2e` working tree.
Both are driven through their **real HTTP API** by the same harness (`eval/run_eval.py`, FastAPI `TestClient`), over the same synthetic corpus and questions.
The baseline is driven the way the old UI drove it (`--legacy-ui`: ordinary search, top-5 chunk ids sent to `/explain`; a follow-up re-sends the *first* question's chunk ids).

## Re-run it

```bash
pip install -r requirements.txt -r requirements-dev.txt
python eval/run_eval.py --label final --out eval/results/final_retrieval.json          # retrieval + isolation, deterministic, no key
python eval/run_eval.py --live --judge --label final-live --out eval/results/final_live.json   # + real answers + LLM judge (needs ANTHROPIC_API_KEY; small cost)
python eval/run_eval.py --compare eval/results/baseline_retrieval.json eval/results/final_retrieval.json
python eval/run_eval.py --rescore eval/results/final_live.json                          # re-apply the abstention rule to saved answers, no API calls
# baseline (needs a checkout of 2e39164 in another directory):
python eval/run_eval.py --app-dir ../studysearch-baseline --legacy-ui --live --judge --model claude-sonnet-5-5 --label baseline-live --out eval/results/baseline_live.json
```

## Test set

* `eval/corpus/`: a synthetic two-notebook corpus. **Notebook A** has 8 files (PDF ×2, PPTX ×2, DOCX, MD ×2, TXT; 37 chunks under the old chunker, 43 passages under the new one). **Notebook B** has 2 files that deliberately *conflict* with A (a different exam time and room, a canary string) and is used only for the isolation check.
* `eval/questions.json`: **48 questions** = 40 answerable + 8 unanswerable, split into **24 "tune"** (looked at while building) and **24 "held-out"** (intended to be unseen while tuning; the split is recorded per question in `questions.json`).
  Categories (answerable): exact 10, paraphrase 8, acronym 4, similar-term 6, split-evidence 3, boundary 1, notes-file 2, follow-up 5, prompt-injection-in-notes 1; plus 8 no-answer.
* Limits you should know: the corpus is small and written by the same author as the code, 20 held-out answerable questions is a small sample (one question = 5 points), and the live run is a single sample from a non-deterministic model.

## 1. Retrieval (measured separately from generation; no model involved; deterministic)

"top-1" = the first returned passage contains the evidence; "top-5 all evidence" = every required evidence passage is in the first 5; "location" = the reported slide/page matches the evidence.

| | baseline | final |
|---|---|---|
| **Held-out** (20 answerable): top-1 | 13/20 (65.0%) | **18/20 (90.0%)** |
| **Held-out**: top-5 all evidence | 16/20 (80.0%) | **20/20 (100%)** |
| Held-out: MRR | 0.722 | 0.938 |
| Tune (20): top-1 / top-5 | 13/20 (65%) / 18/20 (90%) | 16/20 (80%) / 20/20 (100%) |
| All (40): top-1 | 26/40 (65.0%) | 34/40 (85.0%) |
| All (40): top-5 all evidence | 34/40 (85.0%) | **40/40 (100%)** |
| All: MRR | 0.735 | 0.912 |
| Correct slide/page location | 21/26 (80.8%) | 30/30 (100%) |

**Exact-term performance is preserved (and slightly better):** exact-term questions top-1 8/10 → 9/10, top-5 10/10 → 10/10; acronym 4/4 → 4/4; similar-term 6/6 → 6/6 (top-1 5/6 → 5/6).

| category (top-5 all evidence) | baseline | final |
|---|---|---|
| exact | 10/10 | 10/10 |
| acronym | 4/4 | 4/4 |
| similar-term | 6/6 | 6/6 |
| paraphrase | 6/8 | **8/8** (top-1 2/8 → 5/8) |
| follow-up | 4/5 | **5/5** (top-1 2/5 → 4/5) |
| split-evidence | 2/3 | **3/3** |
| boundary / notes-file | 1/3 | **3/3** |

Remaining retrieval misses (final): 6 of 40 answerable questions have the evidence in the top 5 but not at rank 1 (E3 exact, P6, P7, P8 paraphrase, S1 similar, F3 follow-up). Nothing is missing from the top 5.

**Latency (retrieval only, HTTP search call, local machine):** p50 4.8 ms → 65.5 ms, p95 8.7 ms → 103.7 ms. That is the cost of embedding the query locally. Indexing a file is also slower: uploading the 8-file notebook took 0.16 s before and 4.6 s after (about 2.4 s of that is the one-time embedding-model load).

## 2. Isolation (notebook B must never leak into notebook A)

| | baseline | final |
|---|---|---|
| Canary passages from notebook B in retrieval, model context or citations while asking in A | 0 | 0 |
| Another account reading/searching/uploading/listing conversations of notebook A (status codes) | **200, 200, 200, 200** (no access control at all) | 404, 404, 404, 404 |

(Retrieval was never mixed in the baseline because it filtered by notebook id; the difference is that the baseline let anyone who knew an id use the notebook.)

## 3. Generation (live, `claude-sonnet-5-5`, synthetic material only)

Single run each, same 48 questions. The judge is `claude-sonnet-5-5` and only checks that every claim in the answer is supported by the passages the answerer had.

| | baseline* | final |
|---|---|---|
| Requests that failed | **45/48** (HTTP 500, see note); 0/48 once a compatibility shim is applied (the column below uses the shimmed run) | 0/48 |
| Answerable: required facts present in the answer | 37/40 (92.5%) | 39/40 (97.5%) |
| ... held-out only | 18/20 (90%) | 19/20 (95%) |
| Answerable: answer carries a citation to a passage that supports it | **0/40** (the old API returns no citations) | **39/40 (97.5%)** |
| Mean citation precision (cited passages that actually contain the evidence) | n/a | 0.962 (held-out 0.947) |
| Unanswerable correctly declined | 8/8 (in prose; no structured signal) | 8/8 (structured "Not in your notes" card, nothing cited) |
| Answerable wrongly declined | 3/40 | 1/40 |
| Judge: all claims supported by the passages shown | 18/20 judged | 37/37 judged |
| End-to-end p50 (retrieval + model + server) | 3.9 s | 1.2 s (retrieval 74 ms, model 993 ms) |

\* **Baseline note.** The baseline's hard-coded model `claude-sonnet-4-20250514` no longer exists (HTTP 404), so I ran it with `--model claude-sonnet-5-5`. Even then it crashed on 45 of 48 requests: current models sometimes return a `thinking` block first and the old code reads `content[0]["text"]` (HTTP 500). To measure its *answer quality* I added a harness shim that keeps only text blocks (recorded in the result file as `baseline_text_block_shim`). The unshimmed run is kept in `eval/results/baseline_live_raw_crash.json`. The shipped baseline therefore does not work against any current model, which the final code fixes; the table above is the baseline's best case.

**How to read the live numbers honestly.**
* The 37 → 39 gain in "facts present" is **within noise** for n=40 and a single sample; I am not claiming a generation-quality win. The wins that are large and not noise are retrieval (paraphrase top-5 6/8 → 8/8, held-out 16/20 → 20/20), citations (0/40 → 39/40), and access control.
* Declining: with today's model the old prompt *also* declines in prose (8/8; my first scoring said 3/8 because the abstention regex missed "don't say", which I fixed symmetrically and re-applied to both runs). What changed is that the decline is now a structured, saved state with no citations and the closest passages shown separately as "didn't answer".
* The judge number is not comparable: it only saw cited passages in the final run and top-5 candidates in the baseline.

Remaining failure (final, live): **M2** (held-out, split evidence): "How many chromosomes does a human egg cell contain?". The notes say somatic cells have 46 and that meiosis halves the number, but never state the gamete count. Retrieval found both passages; the model declined rather than infer 23. That is a defensible conservative answer, but it counts as a miss against the expected "23".

## 4. Three concrete examples

**A. Retrieval miss fixed (P8, held-out).** Question: *"What should I wear in the laboratory to protect my eyes?"* The evidence is `lab_manual.docx`: "safety goggles must be worn…". The old keyword-only search shares no word with it ("wear/protect/eyes" vs "goggles"), so `lab_manual.docx` was **not in the top 5 at all** (rank 0). Hybrid retrieval returns it at rank 2 (and similarly for P6 "When is the professor available to meet?" → office-hours slide, from absent to rank 4).

**B. Verified citation (browser, clean database).** Deck slide 7 "The makeup exam begins at 4:15 p.m. in Room 218", the regular exam on slide 3. Question *"Where and when do I go if I missed the original exam?"* → *"Go to the makeup exam, which begins at 4:15 p.m. in Room 218 [S2]…"* with chips for **Slide 7** and Slide 8. Clicking Slide 7 opens the passage viewer on `exam_deck.pptx · Slide 7` with the sentence highlighted and slides 6 and 8 as context. The same click works after a page reload, after reopening the saved conversation, and after a server restart (the citation text is snapshotted with the message). Slide 3 (the regular exam) appears only under "Also looked at, not cited".

**C. Correct decline (browser).** *"Can I use a calculator on the exam, and is there a policy on a retake if I fail?"* → a "Not in your notes" card ("I couldn't find the answer to that in your notes. The notes only say to bring a pencil and your student ID…"); nothing is cited as support; the closest passages are listed separately under "Closest passages (they don't answer the question)". With no API key the same question returns the ranked passages and a notice that AI answers aren't set up.

## 5. What is mocked and what is live

| Check | How | What it proves |
|---|---|---|
| `python -m pytest` (154 tests) | Mocked/fixture provider (`FixtureProvider`, lexical, deterministic), local SQLite and a local libsql file, in-memory mail. No network, no key. | Plumbing: access control, request-scoped citation validation, decline path, injection defenses in the prompt builder, streaming/provider-failure/timeout paths, idempotent retries, persistence and legacy-DB migration, reset flow, quiz/flashcard logic, frontend script syntax. **It cannot judge answer quality or detect a provider rejecting a request.** |
| `eval/run_eval.py` (retrieval) | Real app code over HTTP, real local embeddings, no model | The retrieval/isolation tables above. Deterministic. |
| `eval/run_eval.py --live --judge` | Real Anthropic API, synthetic material only | Section 3. Found a bug the suite could not: current models reject the `temperature` parameter (HTTP 400), which the old code and the first version of this branch sent. Fixed; regression test added. |
| Browser acceptance (built-in browser, disposable DB, live model) | Real UI, real model | The user journeys listed in the handoff. |

## 6. Cost and configuration

* Live runs used `claude-sonnet-5-5` for answers (and `claude-haiku-5-5` for follow-up rewriting/query expansion) and a `claude-sonnet-5-5` judge; about 48 answer calls + ~37 judge calls per run on prompts of roughly 6 short passages. Token usage was not metered here; at those sizes a full live run is likely well under a dollar (an estimate, not a metered figure).
* New runtime dependencies: `fastembed` (ONNX runtime, `BAAI/bge-small-en-v1.5`, ~64 MB model downloaded on first use, runs on CPU on the server, no external call), `numpy`, `snowballstemmer`. `SEMANTIC_SEARCH=off` removes the model and falls back to keyword-only search. Measured (`eval/results/final_bm25_only.json`): top-1 34/40 (85.0%), top-5 all-evidence 37/40 (92.5%), held-out top-5 17/20 (85%) vs baseline 80%, p50 24.6 ms. So the new chunking/ranking alone is already no worse than the baseline and slightly better, and the embedding layer is what closes the remaining paraphrase misses (92.5% → 100%).
* Added query latency ≈ 60 ms; upload/indexing slower (first request pays model load).
