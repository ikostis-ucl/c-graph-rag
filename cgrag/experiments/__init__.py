"""Experiments and checks on the retrieval: none of them is part of it, and cgrag.run imports none of them.

Each one is run as `uv run python -m cgrag.experiments.<name>` and writes its report in data/output/<dataset>/.

  relation_llm_check  whether an LLM reads the relations a question asks for, choosing them among those near the
                      entities of the question, against the relations of its gold SPARQL query
"""
