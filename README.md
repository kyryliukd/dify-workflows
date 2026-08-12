# Dify Workflows

Overview
--------
This repository holds plugins, chatflows, and workflows designed to run on the Dify platform. It provides:

- Reusable plugins that expose provider and tool interfaces (audio analysis, TTS, sentence storage/querying, and knowledge-base uploads).
- Example and test chatflows/workflows (YAML files) that orchestrate plugins and demonstrate common usage patterns.
- A small `sentences_api` service and development DB scripts to run local tests.

Repository layout
---------------------------------

- `plugins/`
  - `audio_analyser/` — audio analysis plugin
    - purpose: extract audio metadata, compute spectrograms, and build analysis payloads; used by flows that accept audio uploads.
    - key files: `provider/audio-analyser.py`, `tools/audio-analyser.py`, `main.py`, `manifest.yaml`, `requirements.txt`.

  - `sentences/` — sentence storage and query plugin
    - purpose: persist sentence-level objects, run SELECT/INSERT queries, and serve as a DB-backed toolset for other flows.
    - key files: `provider/sentences.py`, `tools/query_select.py`, `tools/query_execute.py`, `tools/sentences.py`, `utils/db_utils.py`, `manifest.yaml`, `requirements.txt`.

  - `tts/` — text-to-speech plugin
    - purpose: synthesize audio from text using local model checkpoints or model wrappers; includes inference helpers and model artifacts (kept in `work/models`).
    - key files: `provider/tts.py`, `tools/tts.py`, `utils/inference.py`, `work/models/`, `requirements.txt`.

  - `upload_files_to_knowledge_base/` — KB upload plugin
    - purpose: prepare and upload files (documents, zips) into a Dify knowledge base for retrieval and indexing.
    - key files: `provider/upload_files_plugin.py`, `tools/upload_files_plugin.py`, `manifest.yaml`, `requirements.txt`.

- `chatflows_and_workflows/`
  - contains YAML definitions for chatflows / workflows that wire together start/code/LLM/http-request/tool/answer nodes.
  - `flows/` — intended for production or logically organized flows.
  - `tests/` — demo and test flows used during development and QA.
  - Example files and their intent:
    - `spec plugin test.yml` — integration example for plugin wiring and file handling (a copy was placed in `tests/spec-plugin-test.yml`).
    - `spec test.yml` — plugin test that posts audio payloads to an HTTP analyser.
    - `spectrogram.yml` — audio pre-processing pipeline creating spectrograms for further analysis.
    - `Swear identifier.yml` — LLM-driven detection of profanity; produces structured JSON report.
    - `test kb plugin.yml` / `test knowledge base.yml` — demonstrate uploading files into the knowledge base plugin.
    - `test select_insert.yml` — shows SELECT/INSERT DB interactions via `sentences` plugin tools.
    - `test sentences.yml` — demo flow for saving and retrieving sentence data.
    - `test translator and swears.yml` — translator + swear detection orchestration.
    - `Text Extractor.yml` — OCR/text extraction flow chaining translation and swear detection.
    - `tts.yml` — TTS workflow demonstrating text → audio generation.

- `sentences_api/`
  - `main.py` — a small local service to test interactions with the `sentences` plugin and to expose minimal endpoints for development.
  - `start_server.sh` — simple helper script to run the local test server.

- `sentences_db/`
  - `docker-compose.yml` — docker compose to run a local Postgres instance for tests.
  - `init.sql` — DB schema and seed SQL used by the `sentences` plugin.

Why this layout
----------------
The structure groups platform integrations (`plugins/`) separately from orchestration definitions (`chatflows_and_workflows/`) and local dev/testing infrastructure (`sentences_api/`, `sentences_db/`). This makes it straightforward to develop or test a plugin in isolation and then wire it into flows.

How each plugin is typically used
--------------------------------

- `audio_analyser` is called by flows that accept audio files; it returns structured metadata and analysis results consumed by other nodes or tools.
- `sentences` stores detected sentence objects (for example, swear detections or extracted text) and provides query and execute tools for retrieving and modifying data from DB.
- `tts` converts text into playable audio using provided model checkpoints; flows use the `tts` tool node to return audio attachments to end users.
- `upload_files_to_knowledge_base` packages files and sends ingestion requests to the KB; flows use it to populate retrievers for downstream LLMs.

Running locally (quick start)
-----------------------------

1. Create and activate a Python virtual environment (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install plugin dependencies as required (example for `sentences`):

```bash
pip install -r plugins/sentences/requirements.txt
```

3. Start the `sentences_api` test server:

```bash
cd sentences_api
./start_server.sh
# or
python main.py
```

4. For DB-backed tests, start the test Postgres with Docker Compose:

```bash
cd sentences_db
docker compose up -d
# if needed, apply init.sql
```

Notes and best practices
------------------------

- Keep large model artifacts (in `tts/work/models`) out of Git history; use `.gitignore` and external storage for checkpoints.
- Do not store secrets (API keys) in YAML files; use environment variables or Dify workspace secrets.
- When renaming or moving workflow YAMLs, update any external references used by dashboards or automation scripts.

Next steps I can take
---------------------

- Commit this README change to git with a clear message.
- Move/rename remaining workflow YAMLs into `flows/` and `tests/` consistently.
- Add `CONTRIBUTING.md` and developer notes for adding new plugins or flows.

Tell me which of the next steps you'd like me to perform (commit, move files, add CONTRIBUTING.md). 
