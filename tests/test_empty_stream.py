from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core.final_rag_system import FinalRAGChatbot

@pytest.mark.parametrize("fallback", ["A recovered answer.", ""])
def test_empty_stream_is_retried_once_and_never_becomes_sources_only(fallback):
    bot = FinalRAGChatbot.__new__(FinalRAGChatbot)
    bot.role = "User"
    bot.config = {"roles": {"User": {}}, "system": {"enable_source_attribution": True}}
    bot._create_system_prompt = lambda config: "Answer from evidence."
    bot._update_stats = Mock()
    bot.conversation_manager = SimpleNamespace(add_interaction=Mock())
    bot.llm_interface = SimpleNamespace(last_error="", generate_response=Mock(side_effect=[iter([]), fallback]))
    if fallback:
        assert "".join(bot._generate_streaming_response("q", [], [], datetime.now())) == fallback
    else:
        with pytest.raises(RuntimeError, match="no answer"):
            list(bot._generate_streaming_response("q", [], [], datetime.now()))
    assert bot.llm_interface.generate_response.call_count == 2
