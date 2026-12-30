"""Faults found in real use on 25 December 2026: cut-off answers, raw formulas, one paper of three."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core.document_processor import DocumentProcessor  # noqa: E402
from core.final_rag_system import NOT_COVERED, FinalRAGChatbot  # noqa: E402
from core.question_scope import choose_passages, documents_in_scope, is_greeting, search_text  # noqa: E402
from web.render import render  # noqa: E402

PAPERS = ["up/L01.01 - Riemann Stereographic Energy.pdf", "up/L01.02 - EEG Tower Fusion.pdf", "up/I01.01 - What Pharmacogenomics Can Teach.pdf"]


def chunk(source, i, text="x" * 900):
    return {"content": f"{source[3:9]} {i} {text}", "metadata": {"source": source, "chunk_id": i}}


def processor(size=1000, overlap=200):
    return DocumentProcessor({"retrieval": {"chunk_size": size, "chunk_overlap": overlap}})


def test_overlap_is_characters_so_neighbours_are_not_near_copies():
    text = " ".join(f"Sentence number {i} says something of ordinary length here." for i in range(400))
    spans = processor()._split_spans(text)
    assert all(end - start <= 1000 for start, end in spans)
    assert all(0 <= a[1] - b[0] <= 200 for a, b in zip(spans, spans[1:]) if b[0] < a[1])
    assert len(spans) < len(text) / 700  # the old splitter made about eight times as many
    covered = set().union(*(range(s, e) for s, e in spans))
    assert all(i in covered for i, c in enumerate(text) if not c.isspace())


def test_long_table_is_cut_between_rows():
    table = "\n".join(f"Model{i} .{i:03} .{i:03} .{i:03}" for i in range(200))
    chunks = processor()._split_text(table)
    assert len(chunks) > 1
    assert sorted({row for c in chunks for row in c.split("\n")}) == sorted(table.split("\n"))


@pytest.mark.parametrize("question", ["Explain the documents to me, give me an overview",
    "But that is just one paper. there should be multiple papers. How would you reconcile their knowledge?"])
def test_questions_about_the_library_read_every_document(question):
    chunks = [chunk(p, i) for p in PAPERS for i in range(12)]
    chosen = choose_passages(question, chunks, chunks[:20], limit=8, max_chars=9000)
    assert {c["metadata"]["source"] for c in chosen} == set(PAPERS)
    assert {c["doc_number"] for c in chosen} == {1, 2, 3}
    assert sum(len(c["content"]) for c in chosen) <= 9000


def test_scope_follows_the_question():
    assert documents_in_scope("What was the sample size?", PAPERS) == []
    assert documents_in_scope("Summarise the pharmacogenomics talk", PAPERS) == [PAPERS[2]]
    assert documents_in_scope("Compare the Riemann and Tower papers", PAPERS) == PAPERS[:2]


def test_follow_up_is_searched_with_the_previous_question():
    assert search_text("Why did they exclude them?", ["Which subjects were left out?"]).startswith("Which subjects")
    assert search_text("What is the learning rate of the Tower model?", ["Which subjects were left out?"]).startswith("What")
    own = "What do the authors of each EEG paper admit they did not prove?"
    assert search_text(own, ["Write the formula"]) == own
    assert is_greeting("hello?") and not is_greeting("hello, what is RSEC?")


def test_sources_name_only_cited_documents_and_none_when_not_covered():
    bot = FinalRAGChatbot.__new__(FinalRAGChatbot)
    docs = [{**chunk(p, 0), "doc_number": i} for i, p in enumerate(PAPERS, 1)]
    assert bot._format_sources(docs, "It is 0.687 [Doc 2].") == "- [2] L01.02 - EEG Tower Fusion.pdf"
    assert len(bot._format_sources(docs, "No marks.").splitlines()) == 3
    assert bot._format_sources(docs, NOT_COVERED) == ""


def test_the_word_sources_does_not_cut_an_answer():
    bot = FinalRAGChatbot.__new__(FinalRAGChatbot)
    text = "EEG mixes neural and other sources. It is noisy."
    assert bot._strip_source_attribution(text) == text
    assert bot._strip_source_attribution(text + "\n\n---\n\n**Sources**\n- a.pdf") == text


def test_formulas_tables_and_citations_are_drawn():
    page = render("1. **Signal**: $u_e(t)$ and $\\eta_e(t) = \\frac{u_e}{a_e + \\epsilon_n}$ [Doc 1, Doc 2].\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert page.count("<math") == 2 and "$" not in page and "<table>" in page and "<ol>" in page
    assert '<span class="cite">Doc 1</span> <span class="cite">Doc 2</span>' in page
    assert "Document" not in render("Document [Doc 2] says so.")
    assert "$5" in render("It costs $5 and then $10.") and "<math" not in render("It costs $5 and then $10.")


@pytest.mark.parametrize("attack", ["<script>alert(1)</script>", "$\\text{<img src=x onerror=alert(1)>}_a$",
    "$\\text{&lt;img src=x onerror=alert(1)&gt;}_a$", "[x](javascript:alert(1))", "![x](https://evil.example/p.png)",
    "$\\href{javascript:alert(1)}{x}_a$", "\\[ \\style{x:y}{<iframe>} \\]"])
def test_answers_cannot_inject_page_code(attack):
    page = render(attack).lower()
    assert not any(bad in page for bad in ("<script", "<img", "<iframe", 'href="javascript', "<a href=\"java"))


def test_questions_about_all_documents_tell_the_model_so():
    several = [{"content": "a", "whole_documents": 3}]
    assert "All 3 documents" in FinalRAGChatbot._question_text("Reconcile them", several)
    assert FinalRAGChatbot._question_text("How many?", [{"content": "a"}]) == "How many?"


def test_best_value_in_a_table_is_settled_by_code():
    """The 4B model listed .603 and .602 correctly, then called .602 the best."""
    from core.answer_checks import ranking_note
    answer = "| Method | TUAR |\n| :--- | :--- |\n| Logistic | .548±.034 [Doc 3] |\n| EEGNet | .603±.041 [Doc 3] |\n| EEG-Tower | .602±.037 [Doc 3] |\n\nEEG-Tower is best."
    assert "Highest value in the table: TUAR: EEGNet (.603±.041)" in ranking_note("Which one is best?", answer)
    assert "Lowest value in the table: TUAR: Logistic" in ranking_note("Which is lowest?", answer)
    assert ranking_note("Show the scores", answer) == "" and ranking_note("Which is best?", "No table.") == ""


def test_only_broad_questions_get_a_tour_of_every_document():
    chunks = [chunk(p, i) for p in PAPERS for i in range(4)]
    pick = lambda q: choose_passages(q, chunks, chunks, limit=8, max_chars=9000)[0]["whole_documents"]
    assert pick("Give me an overview") == 3 and pick("How would you reconcile the papers?") == 3
    assert pick("Do the two EEG papers use the same datasets?") == 0


TABLE = "Table 2.\nMethod DREAMS TUEV TUAR\nLogistic .990±.011 .616±.020 .548±.034\nEEGNet .795±.090 .626±.011 .603±.041\nEEG-Tower .959±.030 .687±.016 .602±.037\nOn TUEV, the advantage is 5.64 points."


def test_table_order_is_calculated_before_the_model_writes():
    """Real use: the model wrote that 0.959 is higher than 0.990."""
    from core.answer_checks import table_order
    order = table_order(TABLE)
    assert "DREAMS, highest to lowest: Logistic .990±.011 > EEG-Tower .959±.030 > EEGNet .795±.090" in order
    assert "TUAR, highest to lowest: EEGNet .603±.041 > EEG-Tower .602±.037" in order
    assert table_order("Plain text.\nIn 2020 we saw 12\nIn 2021 we saw 15") == ""


def test_numbers_missing_from_the_passages_are_named():
    from core.answer_checks import unsupported_numbers
    assert unsupported_numbers("It scored 0.959 on 1,400 items [Doc 12].", "scored .959±.030 on 1400") == ""
    assert "0.91" in unsupported_numbers("It scored 0.91.", TABLE) or ".91" in unsupported_numbers("It scored 0.91.", TABLE)


def test_citations_open_the_page_the_sentence_came_from():
    from core.answer_checks import citation_pages
    passages = [{"content": "Subjects 88, 92 were excluded", "doc_number": 2, "metadata": {"page": 2}},
                {"content": "The surrogate mean stayed positive", "doc_number": 2, "metadata": {"page": 5}}]
    answer = "Subjects 88 and 92 were excluded [Doc 2]. The surrogate mean was positive [Doc 2]."
    assert citation_pages(answer, passages) == [2, 5]
    page = render(answer, ((2, "/source?path=a.pdf"),), (2, 5))
    assert 'href="/source?path=a.pdf#page=2"' in page and "Doc 2, p. 5</a>" in page


def test_long_paragraphs_are_split_but_lists_tables_and_numbers_are_not():
    text = " ".join(f"Sentence number {i} reports a score of 0.{i}59 for e.g. Method A in this test. [Doc 1]" for i in range(6))
    page = render(text)
    assert page.count("<p>") == 3 and "e.g. Method A" in page and "<p><span" not in page
    bullets = "- " + "One long item. It has more sentences than most. " * 8
    assert render(bullets).count("<li>") == 1 and "<p>" not in render(bullets)


def test_follow_up_keeps_earlier_passages_in_front_and_adds_only_new_ones():
    chunks = [chunk(p, i) for p in PAPERS for i in range(4)]
    first = choose_passages("What was the sample size?", chunks, chunks[4:9], limit=5, max_chars=9000)
    again = choose_passages("Why was it that size?", chunks, chunks[6:12], limit=5, max_chars=9000, earlier=first)
    assert [c["content"] for c in again[:len(first)]] == [c["content"] for c in first]
    contents = [(c["metadata"]["source"], c["metadata"]["chunk_id"]) for c in again]
    assert len(contents) == len(set(contents)) and len(again) <= len(first) + 5


def test_narrow_question_also_reads_around_the_best_match():
    """Real use: "Subjects 88, 92, and 100 ... were excluded" sat just before the best passage and was missed."""
    chunks = [chunk(p, i) for p in PAPERS for i in range(8)]
    ranked = [chunks[12], chunks[2], chunks[20], chunks[5], chunks[17]]
    chosen = choose_passages("Which subjects were excluded?", chunks, ranked, limit=5, max_chars=9000)
    ids = [(c["metadata"]["source"], c["metadata"]["chunk_id"]) for c in chosen]
    assert {(PAPERS[1], 3), (PAPERS[1], 4), (PAPERS[1], 5)} <= set(ids) and len(ids) == 6
    # The first passage of a document has nothing before it, and never borrows from another document.
    first = choose_passages("Which subjects were excluded?", chunks, [chunks[8]], limit=5, max_chars=9000)
    assert {c["metadata"]["source"] for c in first} == {PAPERS[1]} and len(first) == 2


def test_a_requested_table_is_asked_for_beside_the_question():
    """Real use: "in a table" gave bullets; "Table 2" only names one."""
    ask = FinalRAGChatbot._question_text
    assert "Markdown table" in ask("Show the TUAR scores in a table", []) and ask("What does Table 2 show?", []) == "What does Table 2 show?"


def test_a_citation_alone_under_a_table_gets_the_page_of_the_table():
    from core.answer_checks import citation_pages
    passages = [{"content": "EEGNet .603 Logistic .548", "doc_number": 3, "metadata": {"page": 4}},
                {"content": "unrelated words", "doc_number": 3, "metadata": {"page": 2}}]
    assert citation_pages("| EEGNet | .603 |\n| Logistic | .548 |\n\n[Doc 3]", passages) == [4]


def test_a_dead_embedding_model_is_not_reported_as_nothing_found():
    from core.embedding_manager import EmbeddingManager
    manager = EmbeddingManager.__new__(EmbeddingManager)
    manager.vector_store = type("Store", (), {"count": lambda self: 3})()
    manager.documents, manager.config = [{"content": "x"}], {"retrieval": {}}

    def fail(query):
        raise RuntimeError("connection refused")
    manager._embed_query = fail
    with pytest.raises(RuntimeError, match="search model did not answer"):
        manager.retrieve_documents("anything")
