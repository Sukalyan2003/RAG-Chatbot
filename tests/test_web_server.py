"""JSON API of the web page, with a fake engine so no model runs."""
import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from web.server import Engine, create_app  # noqa: E402


class FakeChatbot:
    def __init__(self, role):
        self.role, self.cleared, self.docs = role, False, {"temp_uploads/a.pdf": 3}
        self.embedding_manager = self

    def chat(self, query, stream=True, progress_callback=None):
        progress_callback("retrieving", 2, 5)
        if query == "fail":
            raise RuntimeError("model down")
        yield "Zephyr opens at **09:00**."
        yield "\n\n---\n\n**Sources**\n- library_fixture.txt"

    def get_document_summaries(self):
        return [{"document": Path(s).name, "chunks": n, "source": s} for s, n in self.docs.items()]

    def get_document_count(self):
        return sum(self.docs.values())

    def remove_documents(self, source):
        return self.docs.pop(source, 0)

    def load_documents(self, paths, kind, progress_callback=None):
        progress_callback("embedding", 1, 1)
        for path in paths if isinstance(paths, list) else [paths]:
            self.docs[path] = 1
        return True

    def clear_conversation(self):
        self.cleared = True

    def get_stats(self):
        return {"chunks_loaded": self.get_document_count(), "documents_loaded": len(self.docs)}


@pytest.fixture
def client(tmp_path, monkeypatch):
    config = json.loads((ROOT / "config/config.json").read_text())
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("RAG_CONFIG_PATH", str(path))
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(Engine(factory=FakeChatbot))), path


def wait(client, turn_id):
    for _ in range(100):
        turn = client.get(f"/api/chat/{turn_id}").json()
        if turn["status"] in {"done", "error"}:
            return turn
        time.sleep(0.02)
    raise AssertionError("answer never finished")


def test_answer_streams_to_completion_and_sources_are_separated(client):
    client, _ = client
    turn = client.post("/api/chat", json={"message": "When does Zephyr open?"}).json()
    done = wait(client, turn["id"])
    assert done["answer"] == "Zephyr opens at **09:00**."
    assert done["sources"][0]["name"] == "library_fixture.txt"


def test_a_second_question_never_discards_the_first_answer(client):
    """Real use: in Streamlit a new message cut off the answer still being written."""
    client, _ = client
    first = client.post("/api/chat", json={"message": "first"}).json()
    second = client.post("/api/chat", json={"message": "second"}).json()
    assert wait(client, first["id"])["answer"] and wait(client, second["id"])["answer"]
    assert [t["question"] for t in client.get("/api/chat").json()["turns"]] == ["first", "second"]


def test_model_failure_is_shown_not_hidden(client):
    client, _ = client
    turn = wait(client, client.post("/api/chat", json={"message": "fail"}).json()["id"])
    assert turn["status"] == "error" and "model down" in turn["error"]


def test_documents_upload_list_and_remove(client):
    client, _ = client
    job = client.post("/api/documents", files=[("files", ("notes.txt", b"hello", "text/plain"))]).json()
    for _ in range(100):
        state = client.get(f"/api/jobs/{job['id']}").json()
        if state["status"] in {"done", "error"}:
            break
        time.sleep(0.02)
    assert state["status"] == "done"
    names = [d["document"] for d in client.get("/api/documents").json()["documents"]]
    assert "notes.txt" in names
    assert client.delete("/api/documents", params={"source": "temp_uploads/a.pdf"}).json()["removed"] == 3
    assert client.post("/api/documents", files=[("files", ("x.exe", b"x", "application/octet-stream"))]).status_code == 422


def test_settings_are_validated_and_saved(client):
    client, path = client
    assert client.post("/api/settings", json={"retrieval": {"max_results": 99}}).status_code == 422
    assert client.post("/api/settings", json={"role": "Nobody"}).status_code == 422
    assert client.post("/api/settings", json={"llm": {"temperature": "0.3"}}).json()["ok"]
    assert json.loads(path.read_text())["llm"]["temperature"] == 0.3


def test_cross_site_posts_are_refused(client):
    client, _ = client
    response = client.post("/api/chat", json={"message": "x"}, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


def test_page_and_exports_are_served(client):
    client, _ = client
    assert "Ask your documents" in client.get("/").text
    wait(client, client.post("/api/chat", json={"message": "q"}).json()["id"])
    assert "## q" in client.get("/api/export/chat").text


class SlowChatbot(FakeChatbot):
    closed = False

    def chat(self, query, stream=True, progress_callback=None):
        try:
            for i in range(400):
                yield f"word{i} "
                time.sleep(0.01)
        except GeneratorExit:
            SlowChatbot.closed = True
            raise


def test_waiting_questions_can_be_reordered_removed_and_the_running_one_stopped(client, monkeypatch):
    app = TestClient(create_app(Engine(factory=SlowChatbot)))
    ids = [app.post("/api/chat", json={"message": m}).json()["id"] for m in ("one", "two", "three", "four")]
    app.post(f"/api/chat/{ids[2]}/move", json={"up": True})
    app.post(f"/api/chat/{ids[3]}/cancel")
    assert [t["question"] for t in app.get("/api/chat").json()["turns"]] == ["one", "three", "two"]
    while not app.get(f"/api/chat/{ids[0]}").json()["answer"]:
        time.sleep(0.01)
    app.post(f"/api/chat/{ids[0]}/cancel")
    stopped = app.get(f"/api/chat/{ids[0]}").json()
    assert stopped["status"] == "cancelled" and stopped["answer"].startswith("word0")
    for _ in range(200):  # the next question starts, in the new order
        if app.get(f"/api/chat/{ids[2]}").json()["status"] == "running":
            break
        time.sleep(0.01)
    assert SlowChatbot.closed and app.get(f"/api/chat/{ids[1]}").json()["status"] == "queued"
    app.post("/api/chat/clear")
    assert app.get("/api/chat").json()["turns"] == []


def test_only_indexed_files_open_and_never_as_a_web_page(client, tmp_path):
    client, _ = client
    (tmp_path / "temp_uploads").mkdir()
    (tmp_path / "temp_uploads/a.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "secret.txt").write_text("secret")
    opened = client.get("/source", params={"path": "temp_uploads/a.pdf"})
    assert opened.status_code == 200 and opened.headers["content-type"] == "application/pdf"
    assert opened.headers["content-disposition"].startswith("inline")
    for path in ("secret.txt", "temp_uploads/../secret.txt", "/etc/passwd"):
        assert client.get("/source", params={"path": path}).status_code == 404


def test_a_failed_search_is_shown_as_an_error_not_as_an_answer(tmp_path, monkeypatch):
    class Down(FakeChatbot):
        last_error = ""

        def chat(self, query, stream=True, progress_callback=None):
            self.last_error = "The search model did not answer."
            return "This question could not be answered. The search model did not answer."
    monkeypatch.chdir(tmp_path)
    api = TestClient(create_app(Engine(factory=Down)))
    turn = wait(api, api.post("/api/chat", json={"message": "What is Zephyr?"}).json()["id"])
    assert turn["status"] == "error" and "search model" in turn["error"] and not turn["answer"]
