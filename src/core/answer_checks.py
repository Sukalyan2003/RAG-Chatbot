"""Facts about an answer that code can settle and a small model gets wrong."""
from __future__ import annotations

import re

_HIGH = re.compile(r"\b(best|highest|largest|biggest|most|top|maximum|max|winner|wins?)\b", re.I)
_LOW = re.compile(r"\b(worst|lowest|smallest|least|minimum|min)\b", re.I)
_VALUE = re.compile(r"[-+−]?(?:\d[\d,]*\.?\d*|\.\d+)")


def _number(cell: str):
    match = _VALUE.match(re.sub(r"[$*`\s]", "", cell))
    return float(match.group(0).replace(",", "").replace("−", "-")) if match else None


def ranking_note(question: str, answer: str) -> str:
    """For "which is best/lowest?", the true extreme of each numeric column of a table in the answer."""
    high, low = bool(_HIGH.search(question)), bool(_LOW.search(question))
    if high == low:
        return ""
    notes = []
    for table in re.findall(r"(?:^[ \t]*\|.*\|[ \t]*(?:\n|\Z)){5,}", answer, flags=re.M):
        rows = [[re.sub(r"\[Docs?[^\]]*\]", "", cell).strip() for cell in line.strip().strip("|").split("|")]
                for line in table.strip().splitlines()]
        header, body = rows[0], rows[2:]
        if any(len(row) != len(header) for row in body):
            continue
        for column in range(1, len(header)):
            values = [_number(row[column]) for row in body]
            if None in values:
                continue
            extreme = (max if high else min)(values)
            names = [row[0].strip("*` ") for row, value in zip(body, values) if value == extreme]
            shown = next(row[column] for row, value in zip(body, values) if value == extreme)
            notes.append(f"{header[column].strip('*` ')}: {' and '.join(names)} ({shown})")
    if not notes:
        return ""
    return f"\n\n**Checked by calculation.** {'Highest' if high else 'Lowest'} value in the table: " + "; ".join(notes) + "."


_CELL = r"[-+−]?(?:\d[\d,]*\.?\d*|\.\d+)%?(?:\s?±\s?(?:\d+\.?\d*|\.\d+))?"
_ROW = re.compile(rf"^(?P<name>\D.*?)\s+(?P<cells>{_CELL}(?:\s+{_CELL})*)$")


def table_order(text: str) -> str:
    """The rows of a numeric table in a passage, sorted per column, so the model never has to compare decimals."""
    lines, notes, i = text.splitlines(), [], 0
    while i < len(lines):
        rows, start = [], i
        while i < len(lines) and (match := _ROW.match(lines[i].strip())):
            cells = re.findall(_CELL, match["cells"])
            if rows and len(cells) != len(rows[0][1]):
                break
            rows.append((match["name"], cells))
            i += 1
        header = lines[start - 1].split() if start else []
        if len(rows) >= 3 and len(header) == len(rows[0][1]) + 1 and not any(_VALUE.fullmatch(word) for word in header):
            for column, title in enumerate(header[1:]):
                ordered = sorted(rows, key=lambda row: -_number(row[1][column]))
                notes.append(f"{title}, highest to lowest: " + " > ".join(f"{name} {cells[column]}" for name, cells in ordered))
        i = max(i, start + 1)
    return "(Order calculated from this table)\n" + "\n".join(notes) if notes else ""


def _numbers(text: str) -> set[str]:
    found = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?|\.\d+", text):
        value = raw.replace(",", "").lstrip("0")
        value = value.rstrip("0").rstrip(".") if "." in value else value
        if value and (len(value) > 1 or "." in value):
            found.add(value)
    return found


def unsupported_numbers(answer: str, supplied: str) -> str:
    """A warning naming numbers in the answer that no supplied passage (or the question) contains."""
    missing = _numbers(re.sub(r"\[Docs?[^\]]*\]|\(?pages? \d+\)?", "", answer, flags=re.I)) - _numbers(supplied)
    if not missing:
        return ""
    return ("\n\n**Check these numbers.** Not found in the passages read, so possibly calculated or wrong: "
            + ", ".join(sorted(missing)) + ".")


CITATION = re.compile(r"\[(Docs?\.?\s*\d+(?:\s*(?:,|;|&|and)\s*(?:Docs?\.?\s*)?\d+)*)\]", re.I)


def citation_pages(answer: str, passages: list[dict]) -> list[int | None]:
    """For each citation mark, the page whose passage shares most with the text it stands behind."""
    pages, last = [], 0
    for mark in CITATION.finditer(answer):
        numbers = {int(n) for n in re.findall(r"\d+", mark.group(1))}
        before = answer[max(last, answer.rfind("\n", 0, mark.start())):mark.start()]
        words = set(re.findall(r"[a-z]{4,}|\d+", (before if before.strip() else answer[last:mark.start()]).lower()))
        best, best_score = None, 0.0
        for passage in passages:
            page = passage.get("metadata", {}).get("page")
            if page and passage.get("doc_number") in numbers:
                own = set(re.findall(r"[a-z]{4,}|\d+", passage["content"].lower()))
                score = sum(2.0 if word.isdigit() else 1.0 for word in words & own)
                if score > best_score:
                    best, best_score = page, score
        pages.append(best)
        last = mark.end()
    return pages
