import hashlib
import json
from pathlib import Path

import ollama
from tokenizers import Tokenizer

from src import config

CACHE_DIR = Path(__file__).resolve().parent.parent / "outputs" / "cache"
CHAT_TEMPLATE_TOKENS = 29  # measured: Ollama's chat template + Qwen's default system prompt

tokenizer = Tokenizer.from_pretrained(config.TOKENIZER).compile()


def count_tokens(text):
    return len(tokenizer.encode(text).ids)


def generate(prompt):
    prompt_tokens = count_tokens(prompt) + CHAT_TEMPLATE_TOKENS
    num_predict = config.NUM_CTX - prompt_tokens
    if num_predict <= 0:
        raise ValueError(f"{prompt_tokens} prompt tokens leave no room for output in num_ctx {config.NUM_CTX}")

    options = {
        "num_ctx": config.NUM_CTX,
        "temperature": config.TEMPERATURE,
        "seed": config.SEED,
        "num_predict": num_predict,
    }
    key = hashlib.sha256(json.dumps([config.MODEL, prompt, options]).encode()).hexdigest()
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())["response"]

    response = ollama.chat(model=config.MODEL, messages=[{"role": "user", "content": prompt}], options=options)
    if response.prompt_eval_count != prompt_tokens:
        raise RuntimeError(f"Ollama read {response.prompt_eval_count} prompt tokens, expected {prompt_tokens}")
    if response.done_reason == "length":
        raise RuntimeError(f"output filled the whole context window ({num_predict} tokens) and was cut off")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({
        "model": config.MODEL,
        "options": options,
        "prompt": prompt,
        "response": response.message.content,
        "prompt_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
    }, indent=2))
    return response.message.content
