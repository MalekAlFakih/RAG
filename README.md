## Files

- `ragjudge.py`: API requests, frozen experiment plans, budget control and analysis.
- `prompts/`: overall and claim-by-claim judge prompts.
- `config.json`: model, provider, budget and experiment settings.
- `scripts/prepare_data.py`: prepare the public RAGTruth question-answering data.
- `scripts/verify_run.py`: check saved plans, responses and budget records.
- `tests/`: checks for metrics, parsing, budget control, data splits and retrieval.

## Run the project

Use Python 3.10+ and Git. The project code uses Python's standard library; no pip packages are required. Downloaded data and saved run outputs are not included in this source-only folder.

Prepare the pinned public dataset from the project root:

```powershell
git clone https://github.com/ParticleMedia/RAGTruth data/raw/RAGTruth
git -C data/raw/RAGTruth checkout c103204b9ce28d6bbad859304bf30de72b8ed8fe
python scripts/prepare_data.py
python -m unittest discover -s tests -v
```

The data-split test requires the prepared dataset. The other tests use local examples or mocked API responses.

For a new experiment, set the API key as described below, then freeze and run the pilot:

```powershell
python ragjudge.py freeze --phase pilot
python ragjudge.py run --phase pilot
python ragjudge.py analyze --phase pilot
```

Inspect the pilot before freezing and running the test phase:

```powershell
python ragjudge.py freeze --phase test
python ragjudge.py run --phase test
python ragjudge.py analyze --phase test
```

The `run` commands make paid API calls. Freezing plans and analyzing saved responses do not. Do not overwrite an existing frozen plan or change prepared data after freezing.

For the documentation demo, `python demo.py index` downloads and indexes the pinned documentation. After a test plan exists, `python demo.py freeze` records the demo plan. `python demo.py run` makes paid generation and judging calls.

The recorded benchmark stopped after 1,273 completed evaluation jobs. Analysis used 468 paired valid answers from 149 source questions. A saved early-stop record prevents that run from resuming accidentally. The documentation demo was implemented and retrieval-tested, but its live generation was not executed in that experiment.

## Key

Copy .env.example to .env if needed and set OPENROUTER_API_KEY locally, or use an environment variable.

## Scientific design

- Positive label: at least one assertion lacks evidence support or contradicts evidence. World truth is not sufficient for contextual support.
- Original RAGTruth QA evidence and answers are preserved. Human labels, generator identity, and annotation explanations never enter a judge prompt.
- Official train records are development and official test records remain held out. Source-question groups are disjoint.
- Twelve randomly chosen development source groups, one answer per group, validate format and connection. Seed 20261207. This is a feasibility pilot, not model training.
- The eligible QA test split has 875 answers from 150 sources. All were initially scheduled in shuffled order without using labels. A workload-based early stop, requested before aggregate test scores were inspected, left 1,273 completed judgments and 468 paired valid answers. This is a partially completed planned experiment, not a preselected sample of 468 answers.
- Exclude truncated and incorrect-refusal answers (24 and 143 across all QA records). The test split retains 875 of 900 original responses.
- Any annotated span means unsupported, including implicit_true spans: true in the world but absent from the context. An alternative mapping is explored separately.
- Prompt text, model, provider, thresholds, and metrics are frozen in results/test/plan.json before test calls. Its hash identifies the protocol. No prompts are tuned on test results.
- Each approach makes one stateless API call per answer, temperature 0, explicit reasoning disabled, same 2,048-token cap. The claim approach is a single-call prompting strategy, not an exact RAGAs/FActScore/FaithJudge implementation.
- Test uses 12 workers and shuffled method/example order; pilot used 6. Timings include network/provider latency and are not hardware-independent speed benchmarks.
- At most two attempts for transient transport errors. Malformed or contradictory model JSON is never retried; failures remain visible in coverage.


## Boundaries and attribution

This is a focused replication-style comparison, not a new model or general benchmark. It covers one model/provider, two prompts and one task subset. It does not independently measure world truth, retriever recall, usefulness, abstention quality, or claim-extraction completeness. Public benchmark contamination and annotation ambiguity remain possible. Temperature zero does not guarantee bit-for-bit reproducibility.

AI assistance was used for implementation and analysis. Human labels are credited to RAGTruth; new model outputs are not represented as human labels. Review the code and selected cases before interpreting the results.

## Sources

- Niu et al. (2024), RAGTruth: https://aclanthology.org/2024.acl-long.585/
- Es et al. (2024), RAGAs: https://aclanthology.org/2024.eacl-demo.16/
- Min et al. (2023), FActScore: https://aclanthology.org/2023.emnlp-main.741/
- Tamber et al. (2025), Benchmarking LLM Faithfulness in RAG with Evolving Leaderboards: https://aclanthology.org/2025.emnlp-industry.54/
- OpenRouter routing: https://openrouter.ai/docs/guides/routing/provider-selection
- OpenRouter accounting: https://openrouter.ai/docs/cookbook/administration/usage-accounting
- CPython sources: https://github.com/python/cpython/tree/v3.13.0/Doc/library

