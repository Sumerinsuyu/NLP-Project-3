# NLP-Project-3

We summarize a long government report (11,989 tokens) with a local LLM (Ollama) whose context
window is only 4,096 tokens. The report is split into chunks, each chunk is summarized (Map), and
the chunk summaries are merged into one final summary (Reduce). We compare it with the
human-written reference summary using ROUGE-1, ROUGE-2 and ROUGE-L, and with a naive approach
that only summarizes the beginning of the report.

## Install

You need Python 3.12 and [Ollama](https://ollama.com) (we used 0.40.19).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct-q4_K_M
```

The first run also downloads the report (GovReport dataset) and the Qwen tokenizer from Hugging Face.

## Run

Ollama must be running (open the app or run `ollama serve`). Everything goes through `main.py`,
with one option per step:

```bash
python main.py --llm      # settings, word and token counts, and a test call to the model
python main.py --chunk    # prints every chunk with its token count, then a summary
python main.py --map      # summarizes every chunk (Map)
python main.py --reduce   # runs the whole Map-Reduce and prints the final summary
python main.py --naive    # summarizes only the truncated beginning of the report
python main.py --rouge    # ROUGE scores of both summaries against the reference
```

Options can be combined, for example `python main.py --reduce --naive --rouge` runs everything.
The whole pipeline takes about 3 minutes. Every answer of the model is cached in `outputs/cache/`,
so running it again is instant and gives the same text.

## Results

The results used in the report are saved in `outputs/`:

- `map_summaries.json`: the summary of each chunk
- `mapreduce_summary.txt`: the final Map-Reduce summary
- `naive_summary.txt`: the summary of the naive approach
- `rouge.md`: the ROUGE table

| Summary | Words | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---|---|---|---|
| Map-Reduce | 772 | 0.58 | 0.24 | 0.23 |
| Naive (first 25%) | 425 | 0.51 | 0.17 | 0.23 |

## Change the settings

Everything is in `src/config.py`: the model, `NUM_CTX`, `TEMPERATURE`, `SEED`, the chunk size and the
maximum output length of each call. The prompts are text files in `src/prompts/`. After a change,
run the steps again (the cache only reuses an answer when the model, the prompt and the settings
are exactly the same).

## Code

| File | What it does |
|---|---|
| `src/data.py` | loads the report GAO-20-325 and its reference summary from Hugging Face (fixed commit) |
| `src/llm.py` | counts tokens, calls Ollama, checks that nothing is cut, caches the answers |
| `src/chunking.py` | splits the report into chunks of whole sections (at most 2000 tokens) |
| `src/pipeline.py` | Map and Reduce |
| `src/naive.py` | naive approach: keeps the beginning that fits in one call |
| `src/evaluate.py` | ROUGE scores |
