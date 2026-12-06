"""Study-specific abbreviations copied from the paper text."""

from __future__ import annotations

import re

_GENERIC = {"fmri", "mri", "mni", "pet", "eeg", "ba", "roi"}
_PAREN = re.compile(
    r"([A-Za-z][^()]{0,160}?)\s*\(([A-Z][A-Za-z0-9+\-]{1,12})\)"
)
_NOTE_GLOSS = re.compile(
    r"(?:^|[;\n])\s*([A-Z][A-Za-z0-9+\-]{1,12})\s*[:,]\s*([^.;\n]{3,80})"
)
_TOKEN = re.compile(r"\b([A-Za-z][A-Za-z0-9+\-]{1,12})\b")
_LEADING_NOISE = {"in", "of", "the", "a", "an", "and", "for", "to", "from", "by"}


def harvest_abbreviations(*texts: str | None) -> dict[str, str]:
    """Collect expansions that are written out in the source.

    Args:
        *texts (str | None): Title, abstract, methods, and table notes.

    Returns:
        dict[str, str]: Abbreviation to the noun phrase in the source.
        Generic imaging terms are omitted.
    """
    found: dict[str, str] = {}
    for text in texts:
        if not text:
            continue
        for match in _PAREN.finditer(text):
            _store(found, match.group(2), _noun_phrase(match.group(1)))
        for match in _NOTE_GLOSS.finditer(text):
            _store(found, match.group(1), re.sub(r"\s+", " ", match.group(2)).strip())
    return found


def merge_abbreviations(
    harvested: dict[str, str],
    model_abbreviations: dict[str, str] | None,
    source_text: str,
) -> dict[str, str]:
    """Keep harvested expansions, then model expansions attested in the source.

    Args:
        harvested (dict[str, str]): Expansions copied from the paper.
        model_abbreviations (dict[str, str] | None): Call 1 dictionary.
        source_text (str): Paper text the expansion words must occur in.

    Returns:
        dict[str, str]: Merged dictionary. An invented expansion is dropped.
    """
    merged = dict(harvested)
    source = source_text.lower()
    for key, expansion in (model_abbreviations or {}).items():
        token = str(key).strip()
        phrase = re.sub(r"\s+", " ", str(expansion)).strip()
        if not token or not phrase or token.lower() in _GENERIC:
            continue
        if token in merged:
            continue
        if _words_occur(phrase, source):
            merged[token] = phrase
    return merged


def acronyms_in(
    text: str,
    abbreviations: dict[str, str] | None = None,
) -> list[str]:
    """Return study acronyms in label text.

    Args:
        text (str): Block label.
        abbreviations (dict[str, str] | None): Accepted expansions. A dictionary
            key that appears in the label is included even when it is all capitals.

    Returns:
        list[str]: Tokens such as ``MDDm`` or ``HCm``. An all-capital condition
        word is included only when the dictionary defines it. Generic imaging
        acronyms are omitted.
    """
    found: list[str] = []
    for match in _TOKEN.finditer(text or ""):
        token = match.group(1)
        if token.lower() in _GENERIC or token in found:
            continue
        has_lower = any(character.islower() for character in token)
        has_upper = any(character.isupper() for character in token)
        if has_lower and has_upper:
            found.append(token)
    known = {key.lower(): key for key in (abbreviations or {})}
    for match in _TOKEN.finditer(text or ""):
        token = match.group(1)
        dictionary_key = known.get(token.lower())
        if dictionary_key and dictionary_key not in found and token not in found:
            found.append(token)
    return found


def abbreviation_retry_sentences(
    label_text: str,
    source_text: str,
    abbreviations: dict[str, str],
) -> list[str]:
    """Sentences that mention a label acronym the dictionary does not define.

    Args:
        label_text (str): Outer and inner labels joined.
        source_text (str): Full abstract and methods.
        abbreviations (dict[str, str]): Expansions already accepted.

    Returns:
        list[str]: Up to three source sentences per missing acronym.
    """
    known = {key.lower() for key in abbreviations}
    sentences: list[str] = []
    pieces = re.split(r"(?<=[.!?])\s+", source_text or "")
    for token in acronyms_in(label_text):
        if token.lower() in known:
            continue
        pattern = re.compile(rf"\b{re.escape(token)}\b")
        for piece in pieces:
            if pattern.search(piece) and piece not in sentences:
                sentences.append(piece.strip())
            if len(sentences) >= 3:
                return sentences
    return sentences


def _store(found: dict[str, str], abbreviation: str, expansion: str) -> None:
    token = abbreviation.strip()
    phrase = expansion.strip(" .;")
    if not token or not phrase or token.lower() in _GENERIC:
        return
    if token not in found:
        found[token] = phrase


def _noun_phrase(prefix: str) -> str:
    words = prefix.split()
    last_number = -1
    for index, word in enumerate(words):
        if word.strip(".,").isdigit():
            last_number = index
    if last_number >= 0:
        words = words[last_number + 1 :]
    words = words[-8:]
    while words and (words[0].lower() in _LEADING_NOISE or words[0].isdigit()):
        words = words[1:]
    return " ".join(words).strip()


def _words_occur(phrase: str, source_lower: str) -> bool:
    words = [word.lower() for word in re.findall(r"[A-Za-z]{4,}", phrase)]
    if not words:
        return phrase.lower() in source_lower
    return all(word in source_lower for word in words)
