"""
Final RAG System - Main Module

This module provides a comprehensive RAG (Retrieval-Augmented Generation) system
that combines the best features from multiple AI projects into a single, powerful,
and efficient chatbot system.

Features:
- Multi-format document processing
- Advanced embedding and retrieval
- Role-based access control
- Conversation memory
- Source attribution
- Streaming responses
- Comprehensive logging
"""

import json
import os
import logging
import re
from typing import Callable, Dict, Iterator, List, Optional, Any, Union

NOT_COVERED = "The provided documents do not cover this."

# (stage, current, total) progress callback signature shared across the engine.
ProgressCallback = Callable[[str, Optional[int], Optional[int]], None]


def _safe_report(callback: Optional[ProgressCallback], stage: str, current: Optional[int] = None, total: Optional[int] = None) -> None:
    """Invoke a progress callback while ignoring callback-side exceptions."""
    if callback is None:
        return
    try:
        callback(stage, current, total)
    except Exception:
        logger.debug("Progress callback raised; ignoring", exc_info=True)
from datetime import datetime
from pathlib import Path

# Import custom modules. The fallback keeps direct script execution working.
try:
    from .answer_checks import citation_pages, ranking_note, table_order, unsupported_numbers
    from .document_processor import DocumentProcessor
    from .embedding_manager import EmbeddingManager
    from .llm_interface import LLMInterface
    from .query_analyzer import QueryAnalyzer
    from .question_scope import choose_passages, is_greeting, search_text
    from .conversation_manager import ConversationManager
    from .utils import (
        setup_logging,
        validate_input,
        sanitize_output,
        apply_ollama_env,
        resolve_ollama_tuning,
    )
except ImportError:
    if __package__:
        raise
    from answer_checks import citation_pages, ranking_note, table_order, unsupported_numbers
    from document_processor import DocumentProcessor
    from embedding_manager import EmbeddingManager
    from llm_interface import LLMInterface
    from query_analyzer import QueryAnalyzer
    from question_scope import choose_passages, is_greeting, search_text
    from conversation_manager import ConversationManager
    from utils import (
        setup_logging,
        validate_input,
        sanitize_output,
        apply_ollama_env,
        resolve_ollama_tuning,
    )

logger = logging.getLogger(__name__)


class FinalRAGChatbot:
    """
    A comprehensive RAG chatbot system that provides intelligent document-based
    question answering with advanced features like role-based access control,
    conversation memory, and source attribution.
    """

    def __init__(self, role: str = "User", config_path: str = "config/config.json", custom_config: Optional[Dict] = None):
        """
        Initialize the Final RAG Chatbot system.
        
        Args:
            role: User role (Admin, User, Guest)
            config_path: Path to configuration file
            custom_config: Optional custom configuration dictionary
        """
        self.role = role
        self.config = self._load_config(config_path, custom_config)
        self.initialized = False
        self._start_time = datetime.now()
        self.last_error = ""
        self.last_load_summary = ""
        self._last_passages: List[Dict] = []
        
        # Setup logging
        setup_logging(self.config["system"]["log_level"], self.config["paths"]["logs_dir"])
        logger.info(f"Initializing Final RAG Chatbot for role: {role}")

        # Auto-tune Ollama settings to the detected hardware (VRAM tier
        # picks num_ctx + KV cache type + GPU offload). User-set values in
        # config always win - auto-detection only fills gaps marked
        # "auto" or left out entirely. Disable with system.auto_tune=false.
        tuning = resolve_ollama_tuning(self.config)
        self.config["llm"]["num_ctx"] = tuning["num_ctx"]
        self.config["system"]["ollama_env"] = tuning["ollama_env"]
        if tuning["auto_tune"]:
            logger.info(
                "Auto-tune: tier=%s vram=%.1fGB ram=%.1fGB → num_ctx=%s, ollama_env=%s",
                tuning["tier"],
                tuning["hardware"]["gpu_vram_gb"],
                tuning["hardware"]["ram_gb"],
                tuning["num_ctx"],
                tuning["ollama_env"],
            )
        exported = apply_ollama_env(tuning["ollama_env"])
        if exported:
            logger.info(f"Exported Ollama tuning env: {sorted(exported)}")

        # Initialize components
        self._initialize_components()
        
        # Performance tracking
        self.stats = {
            "queries_processed": 0,
            "average_response_time": 0,
            "total_response_time": 0,
            "errors": 0,
            "successful_responses": 0
        }
        
        logger.info("Final RAG Chatbot initialized successfully")

    def _load_config(self, config_path: str, custom_config: Optional[Dict]) -> Dict:
        """Load configuration from file and merge with custom config."""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            if custom_config:
                config.update(custom_config)
            
            # Ensure required directories exist
            for path_key, path_value in config["paths"].items():
                Path(path_value).mkdir(parents=True, exist_ok=True)
            
            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise

    def _initialize_components(self):
        """Initialize all system components."""
        try:
            # Initialize document processor
            self.document_processor = DocumentProcessor(self.config)
            
            # Initialize embedding manager
            self.embedding_manager = EmbeddingManager(self.config)
            
            # Initialize LLM interface
            self.llm_interface = LLMInterface(self.config)
            
            # Initialize query analyzer
            self.query_analyzer = QueryAnalyzer(self.config, self.llm_interface)
            
            # Initialize conversation manager
            self.conversation_manager = ConversationManager(self.config)
            
            # The vector store loads its durable index during construction.
            self._load_embeddings_cache()
            
            self.initialized = True
            logger.info("All components initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing components: {e}")
            raise

    def _embeddings_cache_path(self) -> str:
        """Return the configured vector-store directory."""
        return str(self.embedding_manager.vector_store.path)

    def _load_embeddings_cache(self):
        """Report vector-store startup state (loading is constructor-owned)."""
        count = self.embedding_manager.vector_store.count()
        if self.embedding_manager.vector_store.compatibility_reset:
            logger.warning(
                "Vector store was incompatible with the configured embedding "
                "model/schema and was cleared; re-ingest documents."
            )
        logger.info("Vector store ready with %s chunks", count)

    def _save_embeddings_cache(self):
        """Flush the vector index to durable storage."""
        try:
            self.embedding_manager.vector_store.save()
            logger.info("Saved vector store")
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")

    def _normalize_source(self, source: Union[str, List[str]]) -> Union[str, List[str]]:
        """Normalize user-entered file paths before document loading."""
        if isinstance(source, list):
            return [self._normalize_source(item) for item in source]

        normalized = source.strip().strip('"').strip("'")
        normalized = normalized.replace("\\ ", " ")
        normalized = os.path.expanduser(normalized)

        # Convert Windows paths pasted into WSL, e.g. C:\Users\Name\file.pdf.
        drive_match = re.match(r"^([A-Za-z]):[\\/](.*)", normalized)
        if drive_match and os.name != "nt":
            drive = drive_match.group(1).lower()
            rest = drive_match.group(2).replace("\\", "/")
            normalized = f"/mnt/{drive}/{rest}"

        return normalized

    def load_documents(
        self,
        source: Union[str, List[str]],
        document_type: str = "auto",
        progress_callback: Optional[ProgressCallback] = None,
    ) -> bool:
        """
        Load documents from various sources.

        Args:
            source: File path, directory path, or list of paths
            document_type: Type of documents (auto, pdf, txt, json, csv, web)
            progress_callback: Optional ``(stage, current, total)`` callback. Stages
                are ``"reading"``, ``"chunking"``, ``"dedup"``, ``"embedding"``,
                ``"storing"``, and ``"saving_cache"``.

        Returns:
            bool: Success status
        """
        if not self.initialized:
            logger.error("System not initialized")
            self.last_error = "System is not initialized"
            return False

        try:
            self.last_error = ""
            self.last_load_summary = ""
            source = self._normalize_source(source)
            logger.info(f"Loading documents from: {source}")

            _safe_report(progress_callback, "reading", None, None)

            # Process documents
            documents = self.document_processor.process_documents(source, document_type)

            if not documents:
                self.last_error = (
                    f"No document chunks were processed from {source!r}. "
                    "Check that the path exists and the file type is supported."
                )
                logger.warning(self.last_error)
                return False

            _safe_report(progress_callback, "chunking", len(documents), len(documents))

            # Generate embeddings
            processed_sources = self._unique_document_sources(documents)
            before_sources = self._unique_document_sources(self.embedding_manager.documents)
            success = self.embedding_manager.add_documents(documents, progress_callback=progress_callback)
            
            if success:
                _safe_report(progress_callback, "saving_cache", None, None)
                self._save_embeddings_cache()
                added = getattr(self.embedding_manager, "last_added_count", len(documents))
                skipped = getattr(self.embedding_manager, "last_skipped_count", 0)
                added_sources = processed_sources - before_sources
                existing_sources = processed_sources & before_sources
                self.last_load_summary = (
                    f"Processed {self._plural(len(processed_sources), 'document')} "
                    f"from {source}; added {self._plural(len(added_sources), 'new document')}"
                )
                if existing_sources:
                    self.last_load_summary += f"; skipped {self._plural(len(existing_sources), 'already-loaded document')}"
                self.last_load_summary += f" ({added} new chunks, {skipped} duplicate chunks)"
                logger.info(self.last_load_summary)
                return True
            else:
                self.last_error = "Failed to generate embeddings for processed documents"
                logger.error(self.last_error)
                return False
                
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Error loading documents: {e}")
            return False

    def chat(
        self,
        query: str,
        stream: bool = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Union[str, Iterator[str]]:
        """
        Process a chat query and return response.

        Args:
            query: User query
            stream: Whether to stream response (None = use config default)
            progress_callback: Optional ``(stage, current, total)`` callback. Stages
                fire in order: ``"validating"``, ``"analyzing"``, ``"retrieving"``,
                ``"context"``, ``"generating"``, ``"done"``. ``current``/``total``
                are ``None`` for indeterminate stages and chunk counts for
                ``"retrieving"`` (``retrieved`` count, ``max_results``).

        Returns:
            Response string when ``stream`` is False. When True, an iterator
            of text deltas suitable for ``st.write_stream``; the source block
            is appended as the final delta and conversation history is
            recorded after the stream is fully consumed.
        """
        start_time = datetime.now()

        try:
            self.last_error = ""
            self.last_truncated = False
            self.last_sources, self.last_citation_pages = [], []
            if hasattr(self.llm_interface, "last_error"):
                self.llm_interface.last_error = ""

            _safe_report(progress_callback, "validating", None, None)

            # Validate input
            if not validate_input(query, self.config):
                return "Sorry, your query contains invalid content. Please try again."

            if is_greeting(query):
                names = [f"- {doc['document']}" for doc in self.get_document_summaries()]
                _safe_report(progress_callback, "done", None, None)
                return ("Hello. Ask me about these documents:\n\n" + "\n".join(names)) if names else (
                    "Hello. Add a document first, then ask me about it.")

            # Check role permissions
            if not self._check_permissions(query):
                return "Sorry, you don't have permission to access this information."

            # Update statistics
            self.stats["queries_processed"] += 1

            logger.info(f"Processing query from {self.role}: {query[:100]}...")

            _safe_report(progress_callback, "analyzing", None, None)

            _safe_report(progress_callback, "retrieving", None, self.config["retrieval"]["max_results"])

            # Search with the user's own words: text added for the model only blurs the match.
            conversation_context = self.conversation_manager.get_context(self.role)
            chunks = self.embedding_manager.documents
            searched = search_text(query, [item["query"] for item in conversation_context])
            ranked = self.embedding_manager.retrieve_documents(
                searched,
                max_results=max(self.config["retrieval"]["max_results"], 20),
                threshold=self.config["retrieval"]["similarity_threshold"]
            )
            relevant_docs = choose_passages(query, chunks, ranked, self.config["retrieval"]["max_results"],
                                            self._context_budget(),
                                            self._last_passages if searched != query else None) if ranked else []
            self._last_passages = relevant_docs

            _safe_report(progress_callback, "retrieving", len(relevant_docs), self.config["retrieval"]["max_results"])

            if not chunks:
                _safe_report(progress_callback, "done", None, None)
                return "There are no documents yet. Add one under Documents, then ask again."

            if not relevant_docs:
                _safe_report(progress_callback, "done", None, None)
                return "I couldn't find any relevant information to answer your question. Please try rephrasing or asking about something else."

            _safe_report(progress_callback, "context", None, None)

            # Generate response
            if stream is None:
                stream = self.config["system"]["enable_streaming"]

            _safe_report(progress_callback, "generating", None, None)

            if stream:
                # Streaming path returns an iterator; finalization happens
                # inside the generator once the consumer drains it.
                return self._generate_streaming_response(
                    query,
                    relevant_docs,
                    conversation_context,
                    start_time=start_time,
                    progress_callback=progress_callback,
                )

            response = self._generate_response(query, relevant_docs, conversation_context)

            _safe_report(progress_callback, "done", None, None)

            # Update conversation history
            self.conversation_manager.add_interaction(self.role, query, response, relevant_docs)

            # Update statistics
            response_time = (datetime.now() - start_time).total_seconds()
            llm_error = getattr(self.llm_interface, "last_error", "")
            if llm_error:
                self.last_error = llm_error
                self.stats["errors"] += 1
                self._update_stats(response_time, False)
            else:
                self._update_stats(response_time, True)

            logger.info(f"Query processed successfully in {response_time:.2f}s")

            return response

        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Error processing query: {e}")
            self.stats["errors"] += 1
            return f"This question could not be answered. {e}"

    def _check_permissions(self, query: str) -> bool:
        """Check if user has permission to access requested information."""
        user_permissions = self.config["roles"].get(self.role, {}).get("permissions", [])
        
        # Simple keyword-based permission checking
        # In production, this should be more sophisticated
        if "financial" in query.lower() and "financial_data" not in user_permissions:
            return False
        
        return True

    def _generate_response(self, query: str, relevant_docs: List[Dict], context: List[Dict]) -> str:
        """Generate a standard response."""
        try:
            # Prepare context for LLM
            document_content = self._context_text(relevant_docs)
            conversation_history = self._history_text(context)
            
            # Create system prompt based on role
            role_config = self.config["roles"].get(self.role, self.config["roles"]["User"])
            
            system_prompt = self._create_system_prompt(role_config)
            
            # Generate response
            response = self.llm_interface.generate_response(
                query=self._question_text(query, relevant_docs),
                context=document_content,
                conversation_history=conversation_history,
                system_prompt=system_prompt
            )

            if getattr(self.llm_interface, "last_error", ""):
                return sanitize_output(response)
            
            response = self._clean_response_text(response)
            response += self._answer_notes(query, response, document_content)

            # Add source attribution if enabled
            if self.config["system"]["enable_source_attribution"]:
                response = self._strip_source_attribution(response)
                sources = self._format_sources(relevant_docs, response)
                if sources:
                    response += f"\n\n---\n\n**Sources**\n{sources}"
            
            return sanitize_output(response)
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise

    def _generate_streaming_response(
        self,
        query: str,
        relevant_docs: List[Dict],
        context: List[Dict],
        start_time: datetime,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Iterator[str]:
        """Stream the LLM answer token-by-token, then append the source block.

        The generator yields plain string deltas so callers can pass it
        directly to ``st.write_stream``. After the LLM stream ends we yield
        the markdown source block (when enabled) and record the interaction
        in conversation history. ``<think>`` blocks are buffered and stripped
        from what reaches the consumer.
        """
        document_content = self._context_text(relevant_docs)
        conversation_history = self._history_text(context)
        role_config = self.config["roles"].get(self.role, self.config["roles"]["User"])
        system_prompt = self._create_system_prompt(role_config)

        accumulated = ""
        think_buffer = ""
        in_think_block = False
        attribution_enabled = self.config["system"]["enable_source_attribution"]

        try:
            for chunk in self.llm_interface.generate_response(
                query=self._question_text(query, relevant_docs),
                context=document_content,
                conversation_history=conversation_history,
                system_prompt=system_prompt,
                stream=True,
            ):
                delta = chunk.get("content", "")
                if not delta:
                    continue

                # Strip <think>...</think> blocks while preserving streaming.
                visible, think_buffer, in_think_block = self._filter_think_stream(
                    delta, think_buffer, in_think_block
                )
                if visible:
                    accumulated += visible
                    yield visible

            self.last_truncated = getattr(self.llm_interface, "last_finish_reason", "") == "length"
            llm_error = getattr(self.llm_interface, "last_error", "")
            if not accumulated.strip() and not llm_error:
                # Some local model runs terminate a stream without visible text.
                # Retry once without streaming; sources alone are not an answer.
                fallback = self.llm_interface.generate_response(
                    query=self._question_text(query, relevant_docs), context=document_content,
                    conversation_history=conversation_history,
                    system_prompt=system_prompt, stream=False,
                )
                if not isinstance(fallback, str) or not fallback.strip():
                    raise RuntimeError("The model returned no answer. Please retry the question.")
                accumulated = sanitize_output(fallback)
                yield accumulated
                llm_error = getattr(self.llm_interface, "last_error", "")
            note = "" if llm_error else self._answer_notes(query, accumulated, document_content)
            if note:
                accumulated += note
                yield note
            if not llm_error and attribution_enabled:
                # Strip any trailing sources block the model produced before
                # appending our own.
                cleaned = self._strip_source_attribution(accumulated)
                if cleaned != accumulated:
                    accumulated = cleaned
                sources = self._format_sources(relevant_docs, accumulated)
                if sources:
                    source_block = f"\n\n---\n\n**Sources**\n{sources}"
                    accumulated += source_block
                    yield source_block

            final_text = sanitize_output(accumulated)

            self.conversation_manager.add_interaction(
                self.role, query, final_text, relevant_docs
            )

            response_time = (datetime.now() - start_time).total_seconds()
            if llm_error:
                self.last_error = llm_error
                self.stats["errors"] += 1
                self._update_stats(response_time, False)
            else:
                self._update_stats(response_time, True)

            logger.info(f"Streaming query processed in {response_time:.2f}s")
        finally:
            _safe_report(progress_callback, "done", None, None)

    @staticmethod
    def _filter_think_stream(
        delta: str, buffer: str, in_think_block: bool
    ) -> tuple:
        """Strip ``<think>...</think>`` spans from a streaming delta.

        Returns ``(visible, new_buffer, new_in_think)``. The buffer holds a
        partial tag fragment that may be completed by a later delta.
        """
        text = buffer + delta
        visible_parts = []
        i = 0
        while i < len(text):
            if in_think_block:
                close_idx = text.lower().find("</think>", i)
                if close_idx == -1:
                    # Still inside the think block; nothing more is visible.
                    return ("".join(visible_parts), "", True)
                i = close_idx + len("</think>")
                in_think_block = False
                continue

            open_idx = text.lower().find("<think>", i)
            if open_idx == -1:
                # No more think tags; emit the rest but hold back any partial
                # tag fragment at the tail so a split tag isn't shown.
                tail = text[i:]
                tail_buffer = ""
                # Hold back the last few chars if they could start a tag.
                for hold in range(min(7, len(tail)), 0, -1):
                    if "<think>".startswith(tail[-hold:].lower()):
                        tail_buffer = tail[-hold:]
                        tail = tail[:-hold]
                        break
                if tail:
                    visible_parts.append(tail)
                return ("".join(visible_parts), tail_buffer, False)

            if open_idx > i:
                visible_parts.append(text[i:open_idx])
            i = open_idx + len("<think>")
            in_think_block = True

        return ("".join(visible_parts), "", in_think_block)

    @staticmethod
    def _answer_notes(query: str, answer: str, supplied: str) -> str:
        """What code can settle about an answer: the true extreme of a table, and numbers no passage contains."""
        return ranking_note(query, answer) + unsupported_numbers(answer, f"{supplied}\n{query}")

    def _context_budget(self) -> int:
        """Characters of passages that fit beside the instructions, the history and the answer.

        Ollama silently drops the start of a prompt that is too long. 2.5 characters per token is
        the low end measured on papers full of numbers and symbols.
        """
        llm = self.config["llm"]
        window = llm.get("num_ctx", llm.get("context_window", 2048))
        return max(1500, int((window - min(llm.get("max_tokens", 1500), window // 2) - 1000) * 2.5))

    @staticmethod
    def _context_text(relevant_docs: List[Dict]) -> str:
        """Passages labelled with their document, so the model can tell documents apart."""
        parts, current = [], None
        for doc in relevant_docs:
            meta = doc.get("metadata", {})
            if meta.get("source") != current:
                current = meta.get("source")
                parts.append(f"=== [Doc {doc.get('doc_number', 1)}] {Path(str(current or 'Unknown')).name} ===")
            page = f"(page {meta['page']})\n" if meta.get("page") else ""
            parts.append(page + doc["content"])
            if order := table_order(doc["content"]):
                parts.append(order)
        return "\n\n".join(parts)

    @staticmethod
    def _question_text(query: str, relevant_docs: List[Dict]) -> str:
        """The question, plus what code already knows about it when it concerns whole documents."""
        whole = max((doc.get("whole_documents", 0) for doc in relevant_docs), default=0)
        if whole < 2:
            if re.search(r"\btable\b(?! \d)", query, re.I):
                return f"{query}\n\n(Give the values as a Markdown table, not bullets: a header row, then one row per item like | name | value |.)"
            return query
        return (f"{query}\n\n(All {whole} documents are supplied above, so this can be answered. Give each document its own "
                "paragraph that opens with its short title in bold and says in two to four sentences what it contributes. "
                "Then write a paragraph on how they fit together: what they share, where they "
                "differ or pull against each other, and what a reader should conclude from all of them, even if their "
                "subjects differ.)")

    def _history_text(self, context: List[Dict]) -> str:
        """The last exchanges, shortened: they explain what a follow-up refers to, not what is true."""
        return "\n".join(f"Q: {item['query']}\nA: {self._strip_source_attribution(item['response'])[:500]}"
                         for item in context[-3:])

    def _create_system_prompt(self, role_config: Dict) -> str:
        """Create system prompt based on role configuration."""
        prompt = f"""You answer questions about the user's documents, using only the passages supplied with each question.

Rules:
- Every passage belongs to a numbered document, shown as [Doc N]. End every paragraph or bullet with the document it came from, written exactly like [Doc 2].
- State facts, numbers and names exactly as the passages give them. Never add outside knowledge.
- Never mix up documents. When a question covers several documents, take each one in turn, say what it contributes, then say how they relate, agree or differ. Comparing, connecting and summarising what the passages say is allowed. If the documents are about different subjects, say so plainly.
- If the passages cover only part of the question, answer that part and name what is missing.
- If the question assumes something the passages contradict, correct it first.
- Before calling a value better, higher or lower than another, use the "Order calculated from this table" lines when they are given. They are exact.
- Leave abbreviations as they are unless a supplied passage spells them out. Never guess what one stands for.
- Only when the passages contain nothing relevant, reply exactly: "{NOT_COVERED}"

Format: Markdown that is easy to scan. Start with one short paragraph that answers the question directly. Leave a blank line, then give the supporting details once: a bullet per item, dataset, document or symbol, each opening with its name in bold; or paragraphs of at most three sentences. Never write one long paragraph, and add no closing summary. When asked for a table, or when comparing three or more items, write a Markdown table with | between the columns, not bullets. Rank only rows of the same table: an ablation is not another method. Write formulas in LaTeX between $ signs. Do not add a list of sources; it is added for you.
Length: {role_config.get('response_length', 'concise')}. A factual question needs one to four sentences."""
        if role_config.get('response_length') == 'brief':
            prompt += "\nKeep responses under 50 words unless asked for more detail."
        elif role_config.get('response_length') == 'detailed':
            prompt += "\nGive a thorough answer with examples from the passages."
        return prompt

    def _cited_sources(self, relevant_docs: List[Dict], answer: str = "") -> List[Dict]:
        """The documents the answer cites, or every document read when it cites none."""
        if answer.strip().startswith(NOT_COVERED) and len(answer.strip()) < len(NOT_COVERED) + 20:
            return []
        pages: Dict[tuple, set] = {}
        for doc in relevant_docs:
            meta = doc.get('metadata', {})
            pages.setdefault((doc.get('doc_number', 0), meta.get('source', 'Unknown')), set()).add(meta.get('page'))
        cited = {int(n) for mark in re.findall(r"\[Docs?[^\]]*\]", answer, flags=re.IGNORECASE) for n in re.findall(r"\d+", mark)}
        shown = [key for key in pages if key[0] in cited] or list(pages)
        return [{"number": number, "source": source, "name": self._display_source(source),
                 "pages": sorted(p for p in pages[(number, source)] if p)} for number, source in shown]

    def _format_sources(self, relevant_docs: List[Dict], answer: str = "") -> str:
        """The cited documents as a Markdown list; also kept as data for the web page's links."""
        self.last_sources = self._cited_sources(relevant_docs, answer)
        self.last_citation_pages = citation_pages(answer, relevant_docs)
        return "\n".join("- " + (f"[{item['number']}] " if item["number"] else "") + item["name"]
                         + (f" (read p. {', '.join(map(str, item['pages']))})" if item["pages"] else "")
                         for item in self.last_sources)

    def _clean_response_text(self, response: Any) -> str:
        """Clean provider-specific noise while keeping markdown formatting."""
        text = response.get("content", "") if isinstance(response, dict) else str(response)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
        return text.strip()

    def _strip_source_attribution(self, response: Any) -> str:
        """Remove previously appended source blocks before reusing model output."""
        text = self._clean_response_text(response)
        # Only a "Sources" heading on its own line; the word inside a sentence is part of the answer.
        text = re.split(r"\n\s*(?:-{3,}\s*)?(?:#+\s*)?(?:\*\*)?Sources(?:\*\*)?:?(?:\*\*)?[ \t]*(?:\n|$)", text,
                        maxsplit=1, flags=re.IGNORECASE)[0].strip()
        text = re.sub(
            r"\n\s*\*{0,2}Source(?:s)?\s*:\s*.*?\*{0,2}\s*$",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return text.strip()

    def _display_source(self, source: str) -> str:
        """Return a readable source label for responses and document lists."""
        if source.startswith(("http://", "https://")):
            return source
        return Path(source).name or source

    def _unique_document_sources(self, documents: List[Dict]) -> set:
        """Return unique source identifiers for document chunks."""
        return {
            doc.get("metadata", {}).get("source", "Unknown")
            for doc in documents
        }

    def _plural(self, count: int, label: str) -> str:
        """Format simple document/count labels."""
        suffix = "" if count == 1 else "s"
        return f"{count} {label}{suffix}"

    def get_document_summaries(self) -> List[Dict[str, Any]]:
        """Return one row per source document instead of one row per chunk."""
        summaries: Dict[str, Dict[str, Any]] = {}

        for doc in self.embedding_manager.documents:
            metadata = doc.get("metadata", {})
            source = metadata.get("source", "Unknown")
            summary = summaries.setdefault(
                source,
                {
                    "document": self._display_source(source),
                    "type": metadata.get("type", "unknown"),
                    "chunks": 0,
                    "source": source,
                },
            )
            summary["chunks"] += 1

        return list(summaries.values())

    def _update_stats(self, response_time: float, success: bool):
        """Update performance statistics."""
        if success:
            self.stats["successful_responses"] += 1
            self.stats["total_response_time"] += response_time
            self.stats["average_response_time"] = (
                self.stats["total_response_time"] / self.stats["successful_responses"]
            )

    def get_stats(self) -> Dict:
        """Get system performance statistics."""
        return {
            **self.stats,
            "documents_loaded": len(self.get_document_summaries()),
            "chunks_loaded": self.embedding_manager.get_document_count(),
            "conversation_history_length": self.conversation_manager.get_history_length(self.role),
            "system_uptime": str(datetime.now() - getattr(self, '_start_time', datetime.now())),
            "last_error": self.last_error
        }

    def clear_conversation(self):
        """Clear conversation history for current role."""
        self.conversation_manager.clear_history(self.role)
        self._last_passages = []
        logger.info(f"Cleared conversation history for {self.role}")

    def clear_documents(self, delete_cache: bool = True) -> Dict[str, Any]:
        """Clear documents and optionally remove persisted vector-store files."""
        cache_path = self._embeddings_cache_path()
        had_persisted_store = self.embedding_manager.vector_store.files_exist()
        self.embedding_manager.clear_cache(delete_persisted=delete_cache)
        cache_deleted = delete_cache and had_persisted_store

        self.last_error = ""
        logger.info("Cleared documents and vector store")
        return {
            "documents_loaded": len(self.get_document_summaries()),
            "chunks_loaded": self.embedding_manager.get_document_count(),
            "cache_deleted": cache_deleted,
            "cache_path": cache_path,
        }

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup resources."""
        try:
            self._save_embeddings_cache()
            logger.info("Final RAG Chatbot shutdown complete")
        except Exception as e:
            logger.error(f"Error during shutdown: {e}")


def main():
    """Main function for CLI usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Final RAG Chatbot System")
    parser.add_argument("--role", default="User", choices=["Admin", "User", "Guest"])
    parser.add_argument("--config", default="config/config.json", help="Configuration file path")
    parser.add_argument("--documents", help="Documents to load (file or directory)")
    parser.add_argument("--interactive", action="store_true", help="Start interactive mode")
    
    args = parser.parse_args()
    
    try:
        with FinalRAGChatbot(role=args.role, config_path=args.config) as chatbot:
            
            # Load documents if specified
            if args.documents:
                print(f"Loading documents from: {args.documents}")
                if chatbot.load_documents(args.documents):
                    print("Documents loaded successfully!")
                else:
                    print("Failed to load documents")
                    return
            
            # Interactive mode
            if args.interactive:
                print(f"\nFinal RAG Chatbot ({args.role} mode)")
                print("Type 'quit' to exit, 'stats' for statistics, 'clear' to clear conversation")
                print("-" * 50)
                
                while True:
                    try:
                        query = input(f"\n{args.role}: ").strip()
                        
                        if query.lower() == 'quit':
                            break
                        elif query.lower() == 'stats':
                            stats = chatbot.get_stats()
                            for key, value in stats.items():
                                print(f"{key}: {value}")
                            continue
                        elif query.lower() == 'clear':
                            chatbot.clear_conversation()
                            print("Conversation cleared!")
                            continue
                        
                        if query:
                            response = chatbot.chat(query)
                            print(f"\nChatbot: {response}")
                        
                    except KeyboardInterrupt:
                        print("\n\nGoodbye!")
                        break
                    except Exception as e:
                        print(f"Error: {e}")
            
            else:
                print("Final RAG Chatbot initialized successfully!")
                print("Use --interactive flag for interactive mode")
                
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
