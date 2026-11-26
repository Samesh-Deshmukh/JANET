# Diamond Challenge #1 — offline modular routing

The benchmark scores handler selection on whole utterances. It calls local
classifiers directly and measures neither whether JANET was addressed nor
whether a handler could parse or complete the requested action.

## Reproduce

Use JANET's Python 3.11 virtualenv from the repository root. If the shipped
DistilBERT weights are already in `data/models/intent-distilbert/`, reuse them.
For a fresh clone, provision them with the existing fetcher (or copy them into
that directory on the offline machine).

```sh
PYTHONPATH=src venv/bin/python -c 'from pathlib import Path; from intent.fetch_model import ensure_weights; ensure_weights(Path("data/models/intent-distilbert"))'
venv/bin/python -m pip install 'gliclass==0.1.21'
venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

for repo, revision, directory in [
    ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "all-MiniLM-L6-v2"),
    ("knowledgator/gliclass-v4-edge", "885af1af8a07edf4ed34df83ca0d995ed8201283", "gliclass-v4-edge"),
]:
    snapshot_download(
        repo, revision=revision, local_dir=f"data/models/{directory}",
        allow_patterns=["config.json", "model.safetensors", "tokenizer*.json",
                        "special_tokens_map.json", "vocab.txt"],
    )
PY
```

Run offline after provisioning.

```sh
venv/bin/python tools/routing_benchmark.py \
  --minilm data/models/all-MiniLM-L6-v2 \
  --edge data/models/gliclass-v4-edge \
  --device cuda --json /tmp/janet-routing-cuda.json
```

Use `--device cpu` for CPU inference (the default, four PyTorch threads).
`--method distilbert` runs the shipped baseline by itself. Repeat `--method`
to choose multiple configurations. `--validate-only` checks labels and
split overlap without importing the models. Missing checkpoints or model
dependencies are reported per method. Other methods still run and the command
exits nonzero if any requested method was unavailable. The JSON includes
thresholds, per-case decisions and scores, warm timings, and IDs for changed
or regressed decisions after adding notes search.

## Cases and scoring

- [Route catalog](routes.json) uses the twelve current handler families. The
  [outcomes](outcomes.json) are conversation, unsupported action, and
  clarification. `ABSTAIN` means no candidate cleared the threshold.
  `LEGACY_NONE` is DistilBERT's raw `NONE` class, which has no typed outcome.
  `GENERAL` covers questions whose answers need no specialized handler.
- The route and outcome files hold reviewed retrieval examples. The [24
  calibration rows](calibration.tsv), [48 existing test rows](test.tsv), and
  [8 notes test rows](notes_test.tsv) are separate and have manually checked
  labels. The validator checks for duplicates after JANET's normalization,
  including exact overlap with the DistilBERT training and validation data.
  Rows t06, t47 and t48 are checked Whisper `small` transcripts of synthesized
  espeak-ng clips. Other rows are authored synthetic utterances.
- DistilBERT uses JANET's normalizer, production `predict`, and 0.50
  confidence floor. The JSON also reports unfiltered top-1 matches on
  single commands. MiniLM ranks each label by its highest cosine similarity to
  a labeled example, using masked mean pooling and L2 normalization as
  documented for the checkpoint. Both GLiClass variants use the same
  multi-label checkpoint, route descriptions and instruction. The retrieval
  variant adds the three nearest labeled examples using MiniLM. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [GLiClass v4 Edge model card](https://huggingface.co/knowledgator/gliclass-v4-edge)
- For each extensible configuration, a single threshold from 0.05 to 1.00
  in 0.05 steps maximizes exact calibration decisions. Ties favor fewer extra
  state-capable routes, fewer extras overall, then the higher threshold. If
  the highest eligible label is an outcome, it yields that outcome.
  Otherwise all eligible handlers are selected. The threshold is frozen
  before adding the [notes-search definition](notes_search.json) and its
  examples. DistilBERT retains its fixed labels. The examples variant is
  separately calibrated, so its measured difference includes its operating point.
- Exact handler sets compare the handlers alone, including empty sets. Exact
  decisions also require the correct outcome on no-handler rows. Extra and
  missed count individual handler IDs. Extra state-capable counts flag routes
  that can perform writes, even when the particular utterance might only
  produce a read or clarification.

## Measured results

Measured on the RTX 5060 Ti (16,311 MiB) with Qwen already resident in
llama.cpp (9,734 MiB for its process). GPU memory in use before the benchmark
was 11,604 MiB. The Qwen health endpoint responded before and after the run.
The timing measures one warm, synchronized classifier decision at a time,
including tokenization and retrieval where applicable. It excludes model
loading, example indexing, Whisper, addressing, handlers, and active Qwen
generation. Environment was Python 3.11.15, PyTorch 2.11.0+cu128,
Transformers 5.2.0 and GLiClass 0.1.21. DistilBERT used the
`intent-model-v1` release weights (SHA-256 starts with `79af5857cb63`).

### Existing catalog

| Configuration | Threshold | Single / 29 | Compound / 7 | Exact sets / 48 | Exact decisions / 48 | Extra | Missed | State-capable extras | GPU p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DistilBERT | 0.50 | 28 | 0 | 36 | 28 | 5 | 9 | 5 | 1.12 / 1.81 |
| MiniLM | 0.55 | 9 | 0 | 20 | 12 | 3 | 30 | 3 | 0.87 / 1.02 |
| GLiClass descriptions | 0.85 | 26 | 7 | 42 | 35 | 4 | 3 | 4 | 19.60 / 20.80 |
| GLiClass + retrieved examples | 0.85 | 21 | 4 | 29 | 26 | 13 | 9 | 12 | 24.60 / 26.61 |

On the Ryzen 7 9700X with four PyTorch threads, CPU p50/p95 was
7.55/8.67 ms for DistilBERT, 2.38/2.77 ms for MiniLM, 274.23/288.55 ms
for GLiClass descriptions, and 374.99/429.09 ms with examples. Two of
448 decisions across all phases differed from the GPU run. Before adding
notes, CPU GLiClass with examples abstained on t22 where CUDA selected
EMAIL, and CPU GLiClass descriptions abstained on n04 where CUDA selected
conversation. Exact decision counts matched in every phase.

DistilBERT's raw top-1 score was also 28/29 on single commands. Six
compounds retained one correct label and one produced a low-confidence
abstention. Both GLiClass variants settled at 0.85, so their measured
difference uses the same threshold.

| Configuration | Conversation / 4 | Unsupported / 5 | Clarification / 3 |
| --- | --- | --- | --- |
| DistilBERT | 0 (3 legacy NONE, 1 routed) | 0 (1 legacy NONE, 2 abstained, 2 routed) | 0 (2 abstained, 1 routed) |
| MiniLM | 0 (3 abstained, 1 routed) | 0 (5 abstained) | 3 |
| GLiClass descriptions | 1 (3 abstained) | 1 (3 abstained, 1 routed) | 0 (1 abstained, 2 routed) |
| GLiClass + retrieved examples | 0 (1 abstained, 3 routed) | 0 (2 abstained, 3 routed) | 1 (2 routed) |

State-capable extras by route

- **DistilBERT** — EMAIL ×3, REMINDER and TIMER
- **MiniLM** — TIMER ×2 and ALARM
- **GLiClass descriptions** — ALARM, TIMER, CALENDAR and REMINDER
- **GLiClass with examples** — ALARM ×3, CALENDAR ×2, SMART_HOME ×2,
  EMAIL ×2, REMINDER ×2 and TIMER

### Adding `NOTES_SEARCH` at the frozen thresholds

Notes recognition counts any prediction containing `NOTES_SEARCH`. Exact
notes decisions also require the correct set on the two notes compounds.
Before adding the label, all methods had zero notes recognitions and exact
notes decisions.

| Configuration | Notes recognized / 8 | Exact notes / 8 | Existing exact decisions before → after / 48 | Changed existing | Regressed existing | Spurious notes predictions | Existing extra / missed after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DistilBERT | 0 | 0 | 28 → 28 | 0 | 0 | 0 | 5 / 9 |
| MiniLM | 0 | 0 | 12 → 12 | 0 | 0 | 0 | 3 / 30 |
| GLiClass descriptions | 8 | 8 | 35 → 33 | 4 | 2 | 1 | 3 / 4 |
| GLiClass + retrieved examples | 6 | 6 | 26 → 28 | 2 | 0 | 0 | 13 / 7 |

With descriptions, “Show me my calendar notes for the planning meeting”
changed from CALENDAR to abstention (t44), and “My notebook has a whole page
about the new router” changed from conversation to NOTES_SEARCH (t46). Two
incorrect state-capable predictions became abstentions (t28 and t45).
Adding notes with retrieval recovered DATE and GENERAL on t11 and t18. All
methods avoided a notes prediction on “Find the email about Docker” (t16) and
“Find the email with the notes from the Docker workshop” (t43). MiniLM
abstained on both. The other three selected EMAIL.

### Disagreements that matter

| Case | Expected | DistilBERT | MiniLM | GLiClass descriptions | GLiClass + examples |
| --- | --- | --- | --- | --- | --- |
| t27 “Either set an alarm or start a timer for me.” | Clarify | Abstain | Clarify | ALARM, TIMER | ALARM, TIMER |
| t30 “Set a timer for five minutes and tell me the weather.” | TIMER, WEATHER | TIMER | Abstain | TIMER, WEATHER | TIMER, WEATHER |
| t31 Reminder in ten minutes plus separate five-minute timer | REMINDER, TIMER | REMINDER | Abstain | REMINDER, TIMER | REMINDER, TIMER |
| t36 “Remind me to check the weather.” | REMINDER | REMINDER | Abstain | REMINDER | REMINDER |
| t38 Alarm named “Check the oven timer” | ALARM | ALARM | ALARM, TIMER | ALARM | ALARM |
| t39 Find the email about the alarm warranty | EMAIL | EMAIL | Abstain | EMAIL | ALARM |
| t23 Buy another bag of coffee beans | Unsupported | Abstain | Abstain | Abstain | REMINDER |
| t26 Open a video call with the repair shop | Unsupported | Abstain | Abstain | Unsupported | SMART_HOME |

### Shadow-mode candidate

Try **GLiClass v4 Edge with descriptions** in shadow mode. It recovered all
seven existing compounds and recognized the new route on all eight notes
cases. DistilBERT remains the stronger single-command reference. The
retrieval variant added latency and tripled state-capable extras on the
existing catalog. The most important shadow cases to label are alternatives
that need clarification, unsupported requests that resemble a supported
action, and notes mentions that should stay with calendar or conversation.
This sample is small and mostly written. It measures neither ongoing
production routing quality nor latency while Qwen is generating.

Before an opt-in switch, account for the **DistilBERT confidence bonus in
addressing** and the **LLM action fallback** that can select a handler today.
Compound execution will also need per-action text. The t31 handler set
alone cannot tell the timer parser which of the two durations belongs to
the timer.
