"""Extract Methods / paradigm text and related sections from article.xml."""

from __future__ import annotations

import json
import re
from pathlib import Path

from lxml import etree

_METHODS_TITLE = re.compile(r"(?i)\b(method|materials)\b")
_PARADIGM_TITLE = re.compile(
    r"(?i)\b(paradigm|stimuli|stimulus|task|procedure|design|"
    r"fmri|image\s+acquisition|data\s+analysis|participants|subjects)\b"
)
_DISCUSSION_TITLE = re.compile(r"(?i)\bdiscuss")


def _local(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _elem_text(el: etree._Element | None, *, max_chars: int | None = None) -> str:
    if el is None:
        return ""
    text = " ".join("".join(el.itertext()).split())
    if max_chars is not None and len(text) > max_chars:
        return text[:max_chars].rstrip() + "…"
    return text


def _sec_title(sec: etree._Element) -> str:
    for child in sec:
        if _local(child.tag) == "title":
            return _elem_text(child)
    return ""


def _find_body(root: etree._Element) -> etree._Element | None:
    for el in root.iter():
        if _local(el.tag) == "body":
            return el
    return None


def _child_secs(parent: etree._Element) -> list[etree._Element]:
    return [c for c in parent if _local(c.tag) == "sec"]


def extract_title_abstract(article_path: Path | str) -> tuple[str, str]:
    tree = etree.parse(str(article_path))
    root = tree.getroot()
    title = ""
    for el in root.iter():
        if _local(el.tag) == "article-title":
            title = _elem_text(el)
            break
    abstract = ""
    for el in root.iter():
        if _local(el.tag) == "abstract":
            abstract = _elem_text(el, max_chars=1500)
            break
    return title, abstract


def extract_methods_chunks(article_path: Path | str) -> dict:
    tree = etree.parse(str(article_path))
    root = tree.getroot()
    body = _find_body(root)

    methods_secs: list[etree._Element] = []
    if body is not None:
        # Top-level and nested methods sections (depth-limited)
        stack = [(sec, 0) for sec in _child_secs(body)]
        while stack:
            sec, depth = stack.pop()
            sec_type = (sec.get("sec-type") or "").lower()
            title = _sec_title(sec)
            if _DISCUSSION_TITLE.search(title):
                continue
            if (
                "methods" in sec_type
                or "materials" in sec_type
                or _METHODS_TITLE.search(title)
            ):
                methods_secs.append(sec)
                continue
            if depth < 2:
                for child in _child_secs(sec):
                    stack.append((child, depth + 1))

    chunks: list[dict] = []
    if methods_secs:
        for sec in methods_secs:
            children = _child_secs(sec)
            if children:
                for child in children:
                    ctitle = _sec_title(child)
                    chunks.append(
                        {
                            "title": ctitle,
                            "text": _elem_text(child, max_chars=4000),
                        }
                    )
            else:
                chunks.append(
                    {
                        "title": _sec_title(sec),
                        "text": _elem_text(sec, max_chars=6000),
                    }
                )
    elif body is not None:
        chunks.append({"title": "body", "text": _elem_text(body, max_chars=4000)})

    preferred = [c for c in chunks if _PARADIGM_TITLE.search(c.get("title") or "")]
    if preferred:
        chunks = preferred + [c for c in chunks if c not in preferred]

    title, abstract = extract_title_abstract(article_path)
    return {
        "title": title,
        "abstract": abstract,
        "methods_chunks": chunks,
        "methods_excerpt": "\n\n".join(
            f"{c['title']}: {c['text']}" if c.get("title") else c["text"]
            for c in chunks[:6]
        )[:8000],
    }


def extract_results_mentions(
    article_path: Path | str, table_id: str, *, max_sentences: int = 2
) -> str:
    tree = etree.parse(str(article_path))
    # Targeted xpath for paragraphs that xref this table
    hits: list[str] = []
    # rid may be exact or space-separated list
    for xref in tree.xpath("//*[local-name()='xref']"):
        rid = xref.get("rid") or ""
        if rid != table_id and table_id not in rid.split():
            continue
        parent = xref.getparent()
        while parent is not None and _local(parent.tag) != "p":
            parent = parent.getparent()
        if parent is None:
            continue
        text = _elem_text(parent)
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
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{pmid}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    data = extract_methods_chunks(article_path)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data
