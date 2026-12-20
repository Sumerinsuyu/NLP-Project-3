import json
from pathlib import Path

from src import config
from src.chunking import chunk_document, pack
from src.llm import CHAT_TEMPLATE_TOKENS, count_tokens, generate

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

MAP_PROMPT = (PROMPTS_DIR / "map.txt").read_text().strip()
REDUCE_PROMPT = (PROMPTS_DIR / "reduce.txt").read_text().strip()


def map_chunks(chunks):
    return [generate(MAP_PROMPT.format(text=chunk), config.MAP_NUM_PREDICT).strip() for chunk in chunks]


def reduce_summaries(summaries):
    budget = config.NUM_CTX - CHAT_TEMPLATE_TOKENS - count_tokens(REDUCE_PROMPT.format(text="")) - config.REDUCE_NUM_PREDICT
    rounds = 0
    while True:
        parts = [f"Part {i + 1}:\n{summary}" for i, summary in enumerate(summaries)]
        groups = pack(parts, "\n\n", budget)
        if len(groups) == 1:
            return generate(REDUCE_PROMPT.format(text=groups[0]), config.REDUCE_NUM_PREDICT).strip(), rounds
        if len(groups) == len(summaries):
            raise RuntimeError("each summary needs its own call, merging cannot shrink them")
        summaries = [generate(REDUCE_PROMPT.format(text=group), config.REDUCE_NUM_PREDICT).strip() for group in groups]
        rounds += 1


def map_reduce(document):
    chunks = chunk_document(document)
    summaries = map_chunks(chunks)
    final, rounds = reduce_summaries(summaries)

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "map_summaries.json").write_text(json.dumps(summaries, indent=2))
    (OUTPUT_DIR / "mapreduce_summary.txt").write_text(final + "\n")
    return chunks, summaries, final, rounds
