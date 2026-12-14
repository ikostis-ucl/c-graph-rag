# c-graph-rag

Constrained Graph-RAG: the context of a question is selected from a textual knowledge graph by a constraint model, under a budget of tokens.

## Method

The graphs are those of `c-graph-rag-data`. A node's text is its text in `nodes.csv` (empty for unnamed CWQ nodes). An edge joins an ordered pair of nodes, and its text is `head name, relation labels, tail name`, with the labels of all the triples of the pair (last dotted part of the relation, underscores as spaces). Tokens are counted with `o200k_base`.

For each question:

1. **Beam search** (`cgrag/beam_search.py`). Paths are grown from each question entity (`q_nodes` of `questions.jsonl`), in either edge direction, without revisiting a node, for at most 4 steps. The text of a path, its edge texts joined by `. `, is scored by the cross-encoder Qwen/Qwen3-Reranker-0.6B (`cgrag/scorers.py`), which gives its probability `p` of relevance to the question. Each step keeps at most 25 paths per entity, by score, and from the second step on at most 25 extensions per path. At a node with more than 200 edges, 200 are followed, its relations ranked by score and taken in turn. A path is not scored at a nameless node: it is carried on through it in the same step (`cgrag/nameless.py`). The cross-encoder runs in bfloat16 on a GPU and in float32 on a CPU. With `--scoring element`, each edge text is scored alone and a path's `p` is the mean of its edges' scores, as Sei et al. average the edge scores of a path. The paths of a question are grown once and cached in `data/cache/beam/`, one cache per graph and per scorer model, precision and instruction, so cwq-test and cwq-test-edge share it.
2. **Answer model** (`cgrag/beam_model.py`). A path is worth `p - gamma * length` (`gamma` = 0.1). A named node that a path of every entity reaches is a candidate answer; its prize `P(v)` is the softmax (temperature 0.1) over the candidates of the mean value of its best paths. The model selects paths, the steps they use, and the candidates they pay, so as to maximize the sum of the prizes of the paid candidates, within the budget; of selections of the same sum (within 10^-9), the one of the fewest tokens. A candidate is paid when the selection holds a path to it from every entity. A step is one line of the context, and its length is the most tokens that line can take. With `--answer-type`, only candidates of the type that the question asks for can be paid, so the paths to the other candidates stay out of the context; with no candidate of the type, the context holds only the entities' names. With `--relations`, a candidate can be paid only when, for each relation the question names (its `relations`), a selected path to it, from any entity, passes a pair of nodes that the relation joins (in either direction, since Freebase states a fact from each end, under a relation and its inverse); with no such candidate, the context holds only the entities' names.
3. **Selection** (`--solver`). `greedy` repeatedly adds the candidate of highest added prize per added token that fits, with the steps of its best paths. `cp-sat` solves the model with OR-Tools CP-SAT (`cgrag/solver.py`, 5 s, 8 threads), from the greedy selection.
4. **Context and answer** (`cgrag/context.py`, `cgrag/generate.py`). The selected steps are written as one tree per entity, one step per line, and the generator (Groq, `openai/gpt-oss-20b`) is told the layout and answers with `ans:` lines.

## Use

Packages are managed with uv. The generator needs `GROQ_API_KEY` in `.env`. The datasets folder is `--data` or `$CGRAG_DATA`. The cross-encoder runs on a GPU when one is available.

```bash
uv sync
uv run python -m cgrag.run --dataset cwq-test --budget 50 75 125 250 500 --solver greedy cp-sat
uv run python -m cgrag.run --dataset cwq-test --budget 50 75 125 250 500 --solver cp-sat --scoring element
uv run python -m cgrag.run --dataset cwq-test-node --budget 50 75 125 250 500 --solver cp-sat
uv run python -m cgrag.run --dataset cwq-test-node --budget 50 75 125 250 500 --solver cp-sat --answer-type
uv run python -m cgrag.run --dataset cwq-test-edge --budget 50 75 125 250 500 --solver cp-sat --relations
uv run python -m cgrag.sweeps.gamma --dataset cwq-eval --budget 500
```

Options of `cgrag.run`: `--budget` (500), `--solver` (cp-sat), `--gamma` (0.1), `--answer-type`, `--relations`, `--max-length` (4), `--width` (25), `--branching` (25), `--hub` (200), `--scoring` (path), `--time-limit` (5), `--threads` (8), `--no-generate` (retrieval only, empty predictions), `--generator`, `--workers`, `--output`. Several values of `--budget`, `--solver` and `--gamma` run every combination, each into its own run file. `cgrag.sweeps.gamma` runs `cgrag.run` once over the values of gamma; its docstring holds the results of the sweep.

The relations of cwq-eval-edge and cwq-test-edge are read from each question by an LLM (GPT-6.1 Sol, through OpenRouter: `OPENROUTER_API_KEY` in `.env`), which picks them among the relations within two edges of the question entities: `uv run python -m cgrag.experiments.relation_llm_check --dataset cwq-test --models openrouter:openai/gpt-6.1-sol --tag sol` writes `data/output/cwq-test/relation-llm-check-sol/rows.jsonl`, which `src/cwq_edge_build.py` of `c-graph-rag-data` reads. Its docstring describes the scores against the gold SPARQL relations.

Run files go to `data/output/<dataset>/B<budget>__<solver>-beam-search[-element][-typed][-rel][-g<gamma>]__cross__<tag>.json`, in the format of `c-graph-rag-eval`, which scores them. The tag is a hash of all the settings (the generator's name, not its prompt), of the questions and of the retrieval code. Answers are saved in `data/output/<dataset>/.partial/` as they come, so an interrupted run resumes. A question the generator fails to answer does not stop the run: it is kept with its retrieval, its run file is not written, and the same command answers it again without retrieving. Answers are also cached across runs in `data/cache/answers/`, by generator, temperature, prompt and message: a context already answered in any run (greedy and CP-SAT, or two budgets, that select the same lines) gets the same answer without a call, as a decoding at temperature 0 would, and is marked `answer_reused`. Besides the keys of the format, each question carries the solver status, objective, bound, gap, the sizes of the instance and of the selection, timings and context tokens.

## Length penalty

This section reports the search of the C-Graph-RAG paper that sets the per-hop length penalty $\gamma$ of the path values, run with CP-SAT on the validation split (cwq-eval, 898 queries) at $W = 25$ and $H = 200$.
The table comes from `table_gamma(runs, gain=False)` in `src/paper.py` of `c-graph-rag-eval`, with every value of $\gamma$ of the search.
The paper sets $\gamma = 0.05$, the highest correctness.

Mean over the budgets $B$ = 50, 75, 125, 250 and 500 (%), the highest in bold and the second highest in italics.

| $\gamma$ | 0 | 0.025 | 0.05 | 0.075 | 0.1 | 0.125 | 0.15 | 0.2 | 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Complete-chain hit | 69.2 | 72.3 | *72.8* | **73.0** | 72.5 | 72.1 | 71.8 | 71.6 | 70.8 |
| Correctness | 64.0 | 66.9 | **67.4** | *67.3* | 66.6 | 66.2 | 65.9 | 65.5 | 64.5 |
