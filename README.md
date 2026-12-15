# aiagent-from-scratch

A Python notebook project managed with [uv](https://docs.astral.sh/uv/).

## Project features

- ReAct agents with tool calling, callbacks, and multi-turn sessions.
- Long-term task memory with ChromaDB. The agent stores task summaries, approaches, answers, and verification status, then injects relevant verified memories into later requests.
- User corrections can update failed or unverified memories. Unverified answers are not treated as confirmed facts.

## Getting started

Sync the project dependencies and create the local environment:

```bash
uv sync
```

Open [notebooks/tools.ipynb](notebooks/tools.ipynb) in VS Code and select the project's `.venv` Python interpreter as its kernel.

Add packages with `uv add <package>` or development tools with `uv add --dev <package>`.

## Long-term memory demo

Open [notebooks/memory.ipynb](notebooks/memory.ipynb) to try the memory workflow: ask a question, provide a correction, inspect the saved memory, and verify recall in a new session.

The demo requires `OPENAI_API_KEY` for the LLM and ChromaDB embeddings. Its current ChromaDB client and in-memory sessions are temporary; data is lost when the notebook kernel or process restarts.
