from pathlib import Path

from src import config
from src.llm import CHAT_TEMPLATE_TOKENS, count_tokens, generate, tokenizer

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
NAIVE_PROMPT = (Path(__file__).resolve().parent / "prompts" / "naive.txt").read_text().strip()


def truncate_tokens(text, max_tokens):
    ids = tokenizer.encode(text).ids[:max_tokens]
    while count_tokens(tokenizer.decode(ids)) > max_tokens:
        ids = ids[:-1]
    return tokenizer.decode(ids)


def naive_summary(document):
    budget = config.NUM_CTX - CHAT_TEMPLATE_TOKENS - count_tokens(NAIVE_PROMPT.format(text="")) - config.REDUCE_NUM_PREDICT
    beginning = truncate_tokens(document, budget)
    summary = generate(NAIVE_PROMPT.format(text=beginning), config.REDUCE_NUM_PREDICT).strip()

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "naive_summary.txt").write_text(summary + "\n")
    return beginning, summary
