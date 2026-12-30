"""
LLM Interface Module

This module provides a unified interface for communicating with various
Language Model providers including:
- Ollama native chat API
- chat-completion compatible HTTP endpoints (via the `openai` Python client)

It handles prompt formatting, response generation, and error handling.
"""

import logging
from typing import Dict, Iterator, List, Any, Union
import json

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    requests = None
    REQUESTS_AVAILABLE = False
    logging.warning("requests package not available")

# The openai Python client is imported lazily only when a chat-completion compatible provider is used.
OpenAI = None
OPENAI_AVAILABLE = False

logger = logging.getLogger(__name__)


class LLMInterface:
    """
    Unified interface for various Language Model providers.
    """

    def __init__(self, config: Dict):
        """
        Initialize the LLM interface.
        
        Args:
            config: System configuration dictionary
        """
        self.config = config
        self.llm_config = config["llm"]
        self.provider = self.llm_config["provider"]
        self.client = None
        self.last_error = ""
        
        # Initialize the appropriate client
        self._initialize_client()

    def _initialize_client(self):
        """Initialize the LLM client based on provider."""
        try:
            if self.provider == "ollama":
                if not REQUESTS_AVAILABLE:
                    raise ImportError("requests package required for Ollama provider")
                self.client = None
                self.llm_config["base_url"] = self.llm_config.get("base_url", "http://localhost:11434").rstrip("/")
                logger.info("Initialized Ollama LLM client")

            elif self.provider == "local" or self.provider == "openai":
                global OpenAI, OPENAI_AVAILABLE
                if OpenAI is None:
                    try:
                        from openai import OpenAI as _OpenAI

                        OpenAI = _OpenAI
                        OPENAI_AVAILABLE = True
                    except ImportError:
                        OPENAI_AVAILABLE = False

                if not OPENAI_AVAILABLE:
                    raise ImportError("openai package required")
                
                self.client = OpenAI(
                    base_url=self.llm_config["base_url"],
                    api_key=self.llm_config["api_key"]
                )
                logger.info(f"Initialized {self.provider} LLM client")
            
            else:
                logger.error(f"Unsupported LLM provider: {self.provider}")
                raise ValueError(f"Unsupported provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Error initializing LLM client: {e}")
            raise

    def generate_response(
        self,
        query: str,
        context: str = "",
        conversation_history: str = "",
        system_prompt: str = "",
        stream: bool = False,
    ) -> Union[str, Iterator[Dict[str, Any]]]:
        """
        Generate a response to a query with context.

        Args:
            query: User query
            context: Relevant document context
            conversation_history: Previous conversation context
            system_prompt: System prompt for the LLM
            stream: When True, return a generator of
                ``{"content": delta, "done": bool, "stats": {...}}``
                chunks. The final chunk has ``done=True`` and may carry
                Ollama token-count stats. Only the Ollama provider streams;
                other providers fall back to a single-chunk generator.

        Returns:
            Generated response string, or a generator of chunk dicts when
            ``stream=True``.
        """
        formatted_prompt = self._format_prompt(query, context, conversation_history)
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": formatted_prompt})

        if stream:
            return self._stream_llm(messages)

        try:
            self.last_error = ""
            return self._call_llm(messages)
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Error generating response: {e}")
            return (
                "I couldn't get a response from the configured LLM. "
                f"Last error: {self.last_error}"
            )

    def _stream_llm(self, messages: List[Dict]) -> Iterator[Dict[str, Any]]:
        """Yield streaming chunks for a chat call.

        Errors are reported in the final ``done`` chunk under ``stats.error``
        and stored in ``self.last_error`` so callers can detect failures
        without try/except around the generator consumer.
        """
        self.last_error = ""
        self.last_finish_reason = ""
        try:
            if self.provider == "ollama":
                yield from self._call_ollama_stream(messages)
                return
            # Fallback for non-Ollama providers: single-chunk pseudo-stream.
            text = self._call_llm(messages)
            yield {"content": text, "done": False}
            yield {"content": "", "done": True, "stats": {}}
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Error streaming response: {e}")
            yield {
                "content": (
                    "I couldn't get a response from the configured LLM. "
                    f"Last error: {self.last_error}"
                ),
                "done": True,
                "stats": {"error": self.last_error},
            }

    def _format_prompt(self, query: str, context: str = "", conversation_history: str = "") -> str:
        """Format the prompt with query and context."""
        prompt_parts = []
        
        # Passages come first: a follow-up that reuses them lets the model skip re-reading them.
        if context:
            prompt_parts.append(f"Context information:\n{context}\n")
        
        if conversation_history:
            prompt_parts.append(f"Previous conversation:\n{conversation_history}\n")

        prompt_parts.append(f"Question: {query}")
        
        return "\n".join(prompt_parts)

    def _call_llm(self, messages: List[Dict]) -> str:
        """Call the LLM with prepared messages."""
        try:
            if self.provider == "ollama":
                return self._call_ollama(messages)

            completion = self.client.chat.completions.create(
                model=self.llm_config["model"],
                messages=messages,
                temperature=self.llm_config.get("temperature", 0.7),
                max_tokens=self.llm_config.get("max_tokens", 2000),
                timeout=self.llm_config.get("timeout", 30)
            )
            
            return completion.choices[0].message.content
            
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Error calling LLM: {e}")
            raise

    def _ollama_options(self) -> Dict[str, Any]:
        """Build the Ollama ``options`` block.

        ``llm.num_ctx`` is the canonical key; ``llm.context_window`` is
        accepted as a deprecated alias. We default to 2048 - on a 4 GB GPU
        prefill scales linearly with context length, so paying for context
        we don't use is the most expensive thing the LLM does.
        """
        num_ctx = self.llm_config.get(
            "num_ctx", self.llm_config.get("context_window", 2048)
        )
        return {
            "temperature": self.llm_config.get("temperature", 0.7),
            "num_predict": self.llm_config.get("max_tokens", 2000),
            "num_ctx": num_ctx,
        }

    def _call_ollama(self, messages: List[Dict]) -> str:
        """Call Ollama's native chat API."""
        response = requests.post(
            f"{self.llm_config['base_url']}/api/chat",
            json={
                "model": self.llm_config["model"],
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": self.llm_config.get("keep_alive", "10m"),
                "options": self._ollama_options(),
            },
            timeout=self.llm_config.get("timeout", 30),
        )
        response.raise_for_status()
        data = response.json()
        message = data.get("message", {})
        content = message.get("content")
        if content is None:
            raise ValueError("Ollama response did not include message.content")
        return content

    def _call_ollama_stream(self, messages: List[Dict]) -> Iterator[Dict[str, Any]]:
        """Stream Ollama's native chat API as NDJSON lines.

        Yields ``{"content": delta, "done": False}`` for each token chunk
        and a final ``{"content": "", "done": True, "stats": {...}}`` that
        carries ``eval_count``/``prompt_eval_count`` and timing fields when
        Ollama reports them.
        """
        response = requests.post(
            f"{self.llm_config['base_url']}/api/chat",
            json={
                "model": self.llm_config["model"],
                "messages": messages,
                "stream": True,
                "think": False,
                "keep_alive": self.llm_config.get("keep_alive", "10m"),
                "options": self._ollama_options(),
            },
            timeout=self.llm_config.get("timeout", 30),
            stream=True,
        )
        response.raise_for_status()

        stats: Dict[str, Any] = {}
        try:
            for raw_line in response.iter_lines():
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    logger.warning("Ollama stream: skipping non-JSON line")
                    continue

                delta = chunk.get("message", {}).get("content", "")
                if delta:
                    yield {"content": delta, "done": False}

                if chunk.get("done"):
                    self.last_finish_reason = chunk.get("done_reason", "")
                    for key in ("eval_count", "prompt_eval_count", "total_duration",
                                "load_duration", "eval_duration", "prompt_eval_duration"):
                        if key in chunk:
                            stats[key] = chunk[key]
                    break
        finally:
            response.close()

        yield {"content": "", "done": True, "stats": stats}
