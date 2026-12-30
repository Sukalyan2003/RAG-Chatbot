"""Turn a model answer into safe HTML: Markdown, tables, formulas and citation marks.

Raw HTML in the answer is always escaped. Formulas become MathML, which browsers draw without a
script; a formula that cannot be converted, or that yields anything but plain MathML, stays as text.
"""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

from latex2mathml.converter import convert
from markdown_it import MarkdownIt

from core.answer_checks import CITATION

_markdown = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")
_CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]+`)", re.S)
_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)", re.S)
_CITATION = re.compile(r"(?:\bDoc(?:ument)?(?: \d+)?\s+)?" + CITATION.pattern, re.I)
_LONG = 280  # characters; a plain paragraph longer than this is shown as several
_SENTENCE = re.compile(r"(?<=[a-z0-9)\]%\ue001*][.!?])((?:\s*\[Docs?[^\]]*\])*)\s+(?!\[Doc)(?=[*\[(\"“]*[A-Z\ue000])")
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|vs|cf|al|Fig|Eq|Dr|Prof|No|approx|etc)\.)$", re.I)
_MATHML = "{http://www.w3.org/1998/Math/MathML}"
_TAGS = {"math", "mrow", "mi", "mo", "mn", "ms", "mtext", "mspace", "msub", "msup", "msubsup", "mfrac", "msqrt", "mroot",
         "munder", "mover", "munderover", "mtable", "mtr", "mtd", "mstyle", "mpadded", "mphantom", "menclose", "mmultiscripts"}


@lru_cache(maxsize=1024)
def _formula(tex: str, block: bool) -> str:
    source = f"<code>{html.escape(tex)}</code>"
    try:
        out = convert(tex.strip().replace("<", r"\lt ").replace(">", r"\gt "), display="block" if block else "inline")
        for node in ET.fromstring(out).iter():
            name = node.tag.removeprefix(_MATHML)
            if name not in _TAGS or any(k.lower().startswith("on") or "href" in k.lower() or k == "style" for k in node.attrib):
                return source
        return out
    except Exception:  # unfinished or unsupported LaTeX is shown as written
        return source


def _sentences(paragraph: str) -> list[str]:
    out, start = [], 0
    for match in _SENTENCE.finditer(paragraph):
        if _ABBREVIATION.search(paragraph[start:match.start()]):
            continue
        out.append(paragraph[start:match.end(1)].strip())
        start = match.end()
    return out + [paragraph[start:].strip()]


def split_paragraphs(text: str) -> str:
    """Break long plain paragraphs after every second sentence. Lists, tables, headings and code stay as they are."""
    blocks = re.split(r"(\n\s*\n)", text)
    for i, block in enumerate(blocks[::2]):
        if len(block) <= _LONG or "```" in block or re.search(r"^\s*(?:[-*+] |\d+[.)] |#|\||>| {4})", block, re.M):
            continue
        sentences = _sentences(block)
        if len(sentences) > 2:
            blocks[2 * i] = "\n\n".join(" ".join(sentences[k:k + 2]) for k in range(0, len(sentences), 2))
    return "".join(blocks)


@lru_cache(maxsize=256)
def render(text: str, links: tuple = (), pages: tuple = ()) -> str:
    """``links`` holds (document number, address) pairs; ``pages`` the page behind each citation mark, in order."""
    formulas: list[str] = []
    text = text.replace("\ue000", "").replace("\ue001", "")

    def keep(match):
        tex = next(group for group in match.groups() if group is not None)
        dollar = match.group(4) is not None
        if dollar and not (re.search(r"[\\^_={}]", tex) or re.fullmatch(r"[A-Za-z]\w?", tex)):
            return match.group(0)  # an amount of money, not a formula
        formulas.append(_formula(tex, match.group(1) is not None or match.group(2) is not None))
        return f"\ue000{len(formulas) - 1}\ue001"

    parts = _CODE.split(text)
    parts[::2] = [_MATH.sub(keep, part) for part in parts[::2]]
    out = _markdown.render(split_paragraphs("".join(parts)))
    addresses, position = dict(links), iter(pages)

    def cite(match):
        page, marks = next(position, None), []
        for number in re.findall(r"[0-9]+", match.group(1)):
            label = f"Doc {number}" + (f", p. {page}" if page and "," not in match.group(1) else "")
            address = addresses.get(int(number))
            if address:
                address += f"#page={page}" if page and not address.startswith("http") else ""
                label = f'<a class="cite" target="_blank" rel="noopener" href="{html.escape(address, quote=True)}">{label}</a>'
            else:
                label = f'<span class="cite">{label}</span>'
            marks.append(label)
        return " ".join(marks)

    out = _CITATION.sub(cite, out)
    return re.sub("\ue000(\\d+)\ue001", lambda m: formulas[int(m.group(1))], out)
