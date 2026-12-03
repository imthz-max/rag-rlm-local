# Local RAG + RLM Document Assistant

Ask questions over your notes without API keys. Python indexes your files in
SQLite. RAG finds matching passages. An RLM-style recursive search splits
a harder question into smaller searches and combines the cited evidence.
This is not the code-executing RLM architecture: the model returns JSON,
never executable Python or shell commands.

## Run on an Apple Silicon Mac

1. Install and open [Ollama](https://ollama.com/download). Install Python 3.11+
   if `python3 --version` is older. The first model download needs internet.
2. Unzip the project and open Terminal in the extracted project folder.
3. Run:

       ollama pull qwen2.5:3b
       python3 rag_rlm.py index docs
       python3 rag_rlm.py search "volunteer leave"
       python3 rag_rlm.py ask "How much leave do Campus Club volunteers get, and when is the event budget due?" --trace

   Expected from the fictional sample files: five days of leave per semester
   and a budget deadline seven days before the event. Confirm citations against
   the named files. Use `--rag-only` to compare against one retrieval pass.

4. Add your own TXT or Markdown files to `docs/` and re-run `index docs`.
   For PDFs that already contain text, use a virtual environment:

       python3 -m venv .venv
       source .venv/bin/activate
       python -m pip install pypdf
       python rag_rlm.py index docs

## What is local

The project reads the document folder you choose and sends retrieved text only
to the loopback Ollama endpoint, with proxies and redirects disabled. Use a
downloaded local model. No API keys, accounts, or cloud services are needed to
run it after setup. The SQLite index contains copies of document text, so don't
share it. To remove a document from retrieval, remove it from the indexed folder
and reindex. This does not securely erase old SQLite pages.

Search uses SQLite FTS5 keyword ranking, not vector embeddings. It can miss
paraphrases; try keywords from your source. Scanned PDFs need OCR first.
Answers may still misinterpret a passage: the program validates that a cited
ID was retrieved, not that the passage proves the claim. Recursive mode caps
the depth at two and the number of additional questions at three. Only sources
shown to the final model can be cited.

More about [Ollama local authentication](https://docs.ollama.com/api/authentication).

## Run the tests

    python3 -m unittest -v
