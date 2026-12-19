import re

from src import config
from src.llm import count_tokens

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def pack(units, separator, max_tokens):
    chunks, current = [], ""
    for unit in units:
        candidate = f"{current}{separator}{unit}" if current else unit
        if count_tokens(candidate) <= max_tokens:
            current = candidate
            continue
        if count_tokens(unit) > max_tokens:
            raise ValueError(f"a single unit has {count_tokens(unit)} tokens, more than {max_tokens}")
        chunks.append(current)
        current = unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(document, max_tokens=config.CHUNK_TOKENS):
    units = []
    for section in document.split("\n\n"):
        if count_tokens(section) <= max_tokens:
            units.append(section)
        else:
            units.extend(pack(SENTENCE_END.split(section), " ", max_tokens))
    return pack(units, "\n\n", max_tokens)
