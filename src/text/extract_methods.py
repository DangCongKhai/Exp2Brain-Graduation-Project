"""Extract Methods / paradigm text and related sections from article.xml."""

from __future__ import annotations

import json
import re
from pathlib import Path

from lxml import etree

_METHODS_TITLE = re.compile(r"(?i)\b(method|materials)\b")
_PARADIGM_TITLE = re.compile(
    r"(?i)\b(paradigm|stimuli|stimulus|task|procedure|design|"
    r"fmri|image\s+acquisition|data\s+analysis)\b"
)

_SUBJECTS_TITLE = re.compile(r"(?i)\b(subjects|participants|participant)\b")
_STIMULI_TITLE = re.compile(r"(?i)\b(stimuli|stimulus)\b")
_COORD_SPACE_TITLE = re.compile(
    r"(?i)\b(fmri|image\s+acquisition|data\s+analysis)\b"
)
_DISCUSSION_TITLE = re.compile(r"(?i)\bdiscuss")
_EXCERPT_CHUNK_LIMIT = 6
_EXCERPT_MAX_CHARS = 8000
_KEYWORD_DENYLIST = {
    "fmri",
    "mri",
    "humans",
    "adult",
    "male",
    "female",
    "magnetic resonance imaging",
}
_MAGNETIC_RESONANCE = re.compile(r"(?i)magnetic resonance")


def _local_tag_name(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _element_text(
    element: etree._Element | None,
    *,
    max_chars: int | None = None,
) -> str:
    if element is None:
        return ""
    text = " ".join("".join(element.itertext()).split())
    if max_chars is not None and len(text) > max_chars:
        return text[:max_chars].rstrip() + "…"
    return text


def _section_body_text(
    section: etree._Element,
    *,
    max_chars: int | None = None,
) -> str:
    """Read a section without copying its own title into the body.

    Args:
        section (etree._Element): One JATS ``<sec>``.
        max_chars (int | None): Optional truncation length.

    Returns:
        str: Paragraph and nested-section text. The section's own ``<title>``
        is omitted, so a heading is not glued to the first sentence.
    """
    parts: list[str] = []
    for child in section:
        if _local_tag_name(child.tag) == "title":
            continue
        text = _element_text(child)
        if text:
            parts.append(text)
    text = " ".join(parts)
    if max_chars is not None and len(text) > max_chars:
        return text[:max_chars].rstrip() + "…"
    return text


def _section_title(section: etree._Element) -> str:
    for child in section:
        if _local_tag_name(child.tag) == "title":
            return _element_text(child)
    return ""


def _find_body(root: etree._Element) -> etree._Element | None:
    for element in root.iter():
        if _local_tag_name(element.tag) == "body":
            return element
    return None


def _child_sections(parent: etree._Element) -> list[etree._Element]:
    return [
        child
        for child in parent
        if _local_tag_name(child.tag) == "sec"
    ]


def extract_keywords(article_path: Path | str) -> list[str]:
    """Read unique JATS ``<kwd>`` strings from an article.

    Args:
        article_path (Path | str): Path to ``article.xml``.

    Returns:
        list[str]: Normalized keywords in document order, de-duplicated.
    """
    tree = etree.parse(str(article_path))
    seen: set[str] = set()
    keywords: list[str] = []
    for element in tree.getroot().iter():
        if _local_tag_name(element.tag) != "kwd":
            continue
        text = " ".join(_element_text(element).split()).strip().lower()
        if not text or text in seen:
            continue
        seen.add(text)
        keywords.append(text)
    return keywords


def kept_keywords(keywords: list[str]) -> list[str]:
    """Drop method-noise keywords used only for split hold-out."""
    kept: list[str] = []
    for keyword in keywords:
        if keyword in _KEYWORD_DENYLIST:
            continue
        if _MAGNETIC_RESONANCE.search(keyword):
            continue
        kept.append(keyword)
    return kept


def _format_chunk_excerpt(chunk: dict) -> str:
    title = chunk.get("title") or ""
    text = chunk.get("text") or ""
    if title:
        return f"{title}: {text}"
    return text


def join_chunk_excerpt(
    chunks: list[dict],
    *,
    limit: int = _EXCERPT_CHUNK_LIMIT,
    max_chars: int = _EXCERPT_MAX_CHARS,
) -> str:
    return "\n\n".join(
        _format_chunk_excerpt(chunk) for chunk in chunks[:limit]
    )[:max_chars]


def _prefer_titled_chunks(
    chunks: list[dict],
    title_pattern: re.Pattern[str],
) -> list[dict]:
    preferred = [
        chunk
        for chunk in chunks
        if title_pattern.search(chunk.get("title") or "")
    ]
    if not preferred:
        return list(chunks)
    return preferred + [chunk for chunk in chunks if chunk not in preferred]


def rewrite_methods_chunks(chunks: list[dict]) -> list[dict]:
    """Drop participant sections; prefer task / stimuli / fMRI titles."""
    kept = [
        chunk
        for chunk in chunks
        if not _SUBJECTS_TITLE.search(chunk.get("title") or "")
    ]
    return _prefer_titled_chunks(kept, _PARADIGM_TITLE)


def coord_space_methods_chunks(chunks: list[dict]) -> list[dict]:
    """Drop participant and stimuli sections; prefer fMRI / acquisition / analysis."""
    kept = [
        chunk
        for chunk in chunks
        if not _SUBJECTS_TITLE.search(chunk.get("title") or "")
        and not _STIMULI_TITLE.search(chunk.get("title") or "")
    ]
    return _prefer_titled_chunks(kept, _COORD_SPACE_TITLE)


def methods_excerpt_from_chunks(chunks: list[dict]) -> str:
    return join_chunk_excerpt(rewrite_methods_chunks(chunks))


def coord_space_excerpt_from_chunks(chunks: list[dict]) -> str:
    return join_chunk_excerpt(coord_space_methods_chunks(chunks))


def extract_title_abstract(article_path: Path | str) -> tuple[str, str]:
    tree = etree.parse(str(article_path))
    root = tree.getroot()
    title = ""
    for element in root.iter():
        if _local_tag_name(element.tag) == "article-title":
            title = _element_text(element)
            break
    abstract = ""
    for element in root.iter():
        if _local_tag_name(element.tag) == "abstract":
            abstract = _element_text(element, max_chars=1500)
            break
    return title, abstract


def extract_methods_chunks(article_path: Path | str) -> dict:
    """Extract title, abstract, and Methods-related text chunks from an article.

    Args:
        article_path (Path | str): Path to a pubget ``article.xml``.

    Returns:
        dict: Keys ``title``, ``abstract``, ``methods_chunks``,
        ``methods_excerpt`` (rewrite, no participant sections), and
        ``coord_space_excerpt`` (fMRI / acquisition / analysis, no stimuli).
    """
    tree = etree.parse(str(article_path))
    root = tree.getroot()
    body = _find_body(root)

    methods_sections: list[etree._Element] = []
    if body is not None:
        # Top-level and nested methods sections (depth-limited)
        stack = [(section, 0) for section in _child_sections(body)]
        while stack:
            section, depth = stack.pop()
            section_type = (section.get("sec-type") or "").lower()
            title = _section_title(section)
            if _DISCUSSION_TITLE.search(title):
                continue
            if (
                "methods" in section_type
                or "materials" in section_type
                or _METHODS_TITLE.search(title)
            ):
                methods_sections.append(section)
                continue
            if depth < 2:
                for child in _child_sections(section):
                    stack.append((child, depth + 1))

    chunks: list[dict] = []
    if methods_sections:
        for section in methods_sections:
            children = _child_sections(section)
            if children:
                for child in children:
                    child_title = _section_title(child)
                    chunks.append(
                        {
                            "title": child_title,
                            "text": _section_body_text(child, max_chars=4000),
                        }
                    )
            else:
                chunks.append(
                    {
                        "title": _section_title(section),
                        "text": _section_body_text(section, max_chars=6000),
                    }
                )
    elif body is not None:
        chunks.append(
            {"title": "body", "text": _element_text(body, max_chars=4000)}
        )

    title, abstract = extract_title_abstract(article_path)
    return {
        "title": title,
        "abstract": abstract,
        "methods_chunks": chunks,
        "methods_excerpt": methods_excerpt_from_chunks(chunks),
        "coord_space_excerpt": coord_space_excerpt_from_chunks(chunks),
    }


def extract_results_mentions(
    article_path: Path | str,
    table_id: str,
    *,
    max_sentences: int = 2,
) -> str:
    """Find result paragraphs that cross-reference a table id.

    Args:
        article_path (Path | str): Path to ``article.xml``.
        table_id (str): Table id to match in ``xref/@rid``.
        max_sentences (int): Maximum paragraphs to concatenate.

    Returns:
        str: Joined paragraph text mentioning the table (may be empty).
    """
    tree = etree.parse(str(article_path))
    hits: list[str] = []
    for xref in tree.xpath("//*[local-name()='xref']"):
        rid = xref.get("rid") or ""
        if rid != table_id and table_id not in rid.split():
            continue
        parent = xref.getparent()
        while parent is not None and _local_tag_name(parent.tag) != "p":
            parent = parent.getparent()
        if parent is None:
            continue
        text = _element_text(parent)
        if text and text not in hits:
            hits.append(text)
        if len(hits) >= max_sentences:
            break
    return " ".join(hits[:max_sentences])


def cache_methods(
    article_path: Path | str,
    cache_dir: Path,
    pmid: int,
) -> dict:
    """Load or write a cached ``extract_methods_chunks`` result for a PMID.

    Args:
        article_path (Path | str): Path to ``article.xml``.
        cache_dir (Path): Directory for ``{pmid}.json`` cache files.
        pmid (int): PubMed ID used as the cache key.

    Returns:
        dict: Cached or freshly extracted methods payload.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = cache_dir / f"{pmid}.json"
    if output_path.exists():
        cached = json.loads(output_path.read_text(encoding="utf-8"))
        if "coord_space_excerpt" in cached:
            return cached
    data = extract_methods_chunks(article_path)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return data
