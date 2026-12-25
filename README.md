# Framework for Artefact-Driven Model Engineering (FAME)

FAME builds FeatureIDE-compatible feature models from textual artefacts using four LLM pipeline families:

- `ss_nonrag` — single-stage prompt-based context conditioning
- `is_nonrag` — iterative prompt-based context conditioning
- `ss_rag` — single-stage retrieval-augmented generation
- `is_rag` — iterative retrieval-augmented generation

## Corpus dependency

The curated source corpus is maintained in the `corpora/fame-corpus`
Git submodule. The FAME repository pins the corpus revision used by this
checkout; corpus files are maintained in the corpus repository itself.

After cloning FAME, initialize the pinned corpus with:

```bash
git submodule update --init --recursive
```

To inspect the corpus build process and catalogue, see
`corpora/fame-corpus/README.md`.

## 1) Initial setup

- See `SETUP.md` for full setup details.
- macOS/Linux quick start:

```bash
./scripts/initial_setup.sh
```

For stable runs, keep the Python environment outside OneDrive. A typical setup is:

```bash
python3 -m venv $HOME/.venvs/fame
source $HOME/.venvs/fame/bin/activate
PYTHONNOUSERSITE=1 python -m pip install --upgrade pip
PYTHONNOUSERSITE=1 python -m pip install -r config/requirements.txt
```

All commands below assume:

```bash
source $HOME/.venvs/fame/bin/activate
export PYTHONNOUSERSITE=1
export PYTHONPATH=$(pwd)
```

## 2) End-to-end launcher

Runs optional preprocessing, then lets you pick RAG / Non-RAG and SS / IS variants.

```bash
python scripts/run_fame.py
```

## 3) Run individual steps

### Preprocessing (ingest + vectorize)

```bash
python scripts/preprocessing_for_rag.py
```

### Single-stage Non-RAG

```bash
python scripts/run_ss_nonrag.py --interactive
```

### Iterative Non-RAG

```bash
python scripts/run_is_nonrag.py --interactive
```

### Single-stage RAG

```bash
python scripts/run_ss_rag.py --interactive
```

### Iterative RAG

```bash
python scripts/run_is_rag.py --interactive
```

## 4) Evaluation helpers

Coverage for a single FM:

```bash
python scripts/coverage_fm.py \
  --gt data/ground_truth/federation.xml \
  --pred results/rag/ss-rgfm/fm/your_model.xml
```

Well-formedness / XSD conformance:

```bash
python scripts/check_wellformed.py \
  --xml results/rag/ss-rgfm/fm/your_model.xml \
  --xsd prompts/specifications/feature_model_featureide.xsd
```

Duplicate feature names:

```bash
python scripts/check_feature_duplicates.py \
  --xml results/rag/ss-rgfm/fm/your_model.xml
```

## 5) Outputs and directories

Main output locations:

- generated FMs: `results/**/fm/`
- pipeline reports / metadata: `results/**/reports/`
- top-ranked FMs: `results/**/top_fm/`
- overall analysis datasets: `results/analysis/`
- curated final FMs: `final_fm/`

## 6) Environment notes

- Chroma database defaults to:
  - `data/chroma_db`
- Ollama embedding default:
  - `OLLAMA_EMBED_MODEL=nomic-embed-text`
- evaluation embedding default:
  - `all-mpnet-base-v2`

If the repository is stored under OneDrive, keep at least these outside OneDrive:

- Python virtual environments
- Chroma persistent storage
- temporary runtime / analysis copies

For more setup detail, read `SETUP.md`.
