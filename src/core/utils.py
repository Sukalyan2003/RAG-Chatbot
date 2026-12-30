"""
Utilities Module

This module provides common utility functions for the RAG system including:
- Logging setup and configuration
- Input validation and sanitization  
- Output formatting and sanitization
- File operations and path handling
- Performance monitoring utilities
"""

import os
import re
import logging
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
from pathlib import Path

# Rich for beautiful console output
try:
    from rich.console import Console
    from rich.logging import RichHandler
    RICH_AVAILABLE = True
    console = Console(stderr=True)
except ImportError:
    RICH_AVAILABLE = False
    console = None


def setup_logging(log_level: str = "INFO", log_dir: str = "logs") -> logging.Logger:
    """
    Set up logging configuration for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory to store log files
        
    Returns:
        Configured logger instance
    """
    try:
        # Create logs directory if it doesn't exist
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Configure logging format
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        date_format = "%Y-%m-%d %H:%M:%S"
        
        # Clear any existing handlers and close file descriptors.
        root_logger = logging.getLogger()
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
            handler.close()
        
        # Set up file handler
        log_file = os.path.join(log_dir, f"rag_system_{datetime.now().strftime('%Y%m%d')}.log")
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_formatter = logging.Formatter(log_format, date_format)
        file_handler.setFormatter(file_formatter)
        
        # Set up console handler
        if RICH_AVAILABLE:
            console_handler = RichHandler(console=console, rich_tracebacks=True)
        else:
            console_handler = logging.StreamHandler()
        
        console_handler.setLevel(getattr(logging, log_level.upper()))
        
        if not RICH_AVAILABLE:
            console_formatter = logging.Formatter(log_format, date_format)
            console_handler.setFormatter(console_formatter)
        
        # Configure root logger
        root_logger.setLevel(getattr(logging, log_level.upper()))
        root_logger.addHandler(file_handler)
        root_logger.addHandler(console_handler)
        
        # Log startup message
        logger = logging.getLogger(__name__)
        logger.info(f"Logging initialized - Level: {log_level}, File: {log_file}")
        
        return logger
        
    except Exception as e:
        print(f"Error setting up logging: {e}")
        # Fallback to basic logging
        logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO))
        return logging.getLogger(__name__)


def validate_input(text: str, config: Dict) -> bool:
    """
    Validate user input for safety and compliance.
    
    Args:
        text: Input text to validate
        config: System configuration
        
    Returns:
        True if input is valid, False otherwise
    """
    try:
        if not isinstance(text, str):
            return False
        
        # Check if input validation is enabled
        if not config.get("security", {}).get("enable_input_validation", True):
            return True
        
        # Length validation
        max_length = config.get("security", {}).get("max_query_length", 1000)
        if len(text) > max_length:
            logging.warning(f"Input exceeds maximum length: {len(text)} > {max_length}")
            return False
        
        # Empty input check
        if not text.strip():
            return False
        
        # Character validation - allow only printable characters and common unicode
        if not all(c.isprintable() or c.isspace() for c in text):
            logging.warning("Non-printable characters detected in input")
            return False
        
        return True
        
    except Exception as e:
        logging.error(f"Error validating input: {e}")
        return False


def sanitize_output(text: str) -> str:
    """
    Sanitize output text for safe display.
    
    Args:
        text: Output text to sanitize
        
    Returns:
        Sanitized text
    """
    try:
        if not isinstance(text, str):
            text = str(text)
        
        # Remove potential HTML/script tags
        text = re.sub(r'</?[A-Za-z][^<>]*>', '', text)  # not "p < 0.05 ... > 3"
        
        # Remove excessive horizontal whitespace while preserving markdown line breaks.
        lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines()]
        text = "\n".join(lines)
        text = re.sub(r'\n{3,}', '\n\n', text).strip()
        
        # Limit length to prevent extremely long outputs
        max_output_length = 10000
        if len(text) > max_output_length:
            text = text[:max_output_length] + "... (truncated)"
        
        return text
        
    except Exception as e:
        logging.error(f"Error sanitizing output: {e}")
        return "Error processing response"


_OLLAMA_ENV_MAP = {
    "keep_alive": "OLLAMA_KEEP_ALIVE",
    "kv_cache_type": "OLLAMA_KV_CACHE_TYPE",
    "num_gpu": "OLLAMA_NUM_GPU",
}


def _probe_gpu_vram_gb() -> float:
    """Best-effort GPU VRAM probe.

    Tries ``nvidia-smi`` first (no Python deps, fast). Returns 0.0 if the
    binary isn't on PATH or no NVIDIA GPU is present. We deliberately do
    not import ``torch`` here - pulling torch in for a hardware probe
    would defeat the purpose on torch-less installs.
    """
    import subprocess
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        lines = out.decode().strip().splitlines()
        if lines:
            # Value is in MiB; convert to GB.
            return float(lines[0].strip()) / 1024.0
    except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.CalledProcessError, ValueError):
        pass
    return 0.0


def detect_hardware() -> Dict[str, Any]:
    """Snapshot the host's hardware for tuning decisions."""
    info: Dict[str, Any] = {
        "gpu_vram_gb": _probe_gpu_vram_gb(),
        "ram_gb": 0.0,
        "cpu_count": os.cpu_count() or 0,
    }
    try:
        import psutil  # local import - keeps utils.py import-cheap
        info["ram_gb"] = psutil.virtual_memory().total / (1024 ** 3)
    except ImportError:
        pass
    return info


def _vram_tier(vram_gb: float) -> str:
    """Bucket VRAM into qualitative tiers used by the auto-tuner."""
    if vram_gb <= 0.0:
        return "cpu"
    if vram_gb < 5.0:
        return "tight"  # 4 GB-class cards (e.g., GTX 1650)
    if vram_gb < 9.0:
        return "mid"    # 6-8 GB cards
    return "ample"      # 12 GB+ cards


def auto_tune_defaults(hardware: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Pick reasonable Ollama settings given the detected hardware.

    Returns a dict shaped like the ``system.ollama_env`` config block plus
    a top-level ``num_ctx``. Callers merge user-supplied overrides over
    the top so explicit config always wins.
    """
    hw = hardware or detect_hardware()
    tier = _vram_tier(hw["gpu_vram_gb"])

    if tier == "cpu":
        return {
            "num_ctx": 2048,
            "ollama_env": {
                "keep_alive": "10m",
                "kv_cache_type": "f16",
                "num_gpu": 0,
            },
        }
    if tier == "tight":
        # Aggressive VRAM diet - q8 KV cache, capped context, keep model loaded.
        return {
            "num_ctx": 2048,
            "ollama_env": {
                "keep_alive": "24h",
                "kv_cache_type": "q8_0",
                "num_gpu": 999,
            },
        }
    if tier == "mid":
        return {
            "num_ctx": 4096,
            "ollama_env": {
                "keep_alive": "24h",
                "kv_cache_type": "f16",
                "num_gpu": 999,
            },
        }
    # Ample VRAM
    return {
        "num_ctx": 8192,
        "ollama_env": {
            "keep_alive": "24h",
            "kv_cache_type": "f16",
            "num_gpu": 999,
        },
    }


def _is_auto(value: Any) -> bool:
    """Treat None and the literal string ``"auto"`` as "please auto-tune"."""
    return value is None or (isinstance(value, str) and value.strip().lower() == "auto")


def resolve_ollama_tuning(config: Dict[str, Any]) -> Dict[str, Any]:
    """Merge config-provided values with hardware-derived defaults.

    Rules:
    - Missing keys (or ``"auto"``) get filled from ``auto_tune_defaults()``.
    - Explicit user values win - auto-tune never overrides them.
    - When ``system.auto_tune`` is ``false``, no detection runs; only
      config-provided values are used.

    Returns ``{"num_ctx": int, "ollama_env": {...}, "hardware": {...},
    "auto_tune": bool, "tier": str}`` - the last three are for logging.
    """
    system_cfg = config.get("system") or {}
    llm_cfg = config.get("llm") or {}
    auto_tune = bool(system_cfg.get("auto_tune", True))

    user_env = dict(system_cfg.get("ollama_env") or {})
    user_num_ctx = llm_cfg.get("num_ctx")

    hardware = detect_hardware() if auto_tune else {
        "gpu_vram_gb": 0.0, "ram_gb": 0.0, "cpu_count": os.cpu_count() or 0
    }

    if auto_tune:
        defaults = auto_tune_defaults(hardware)
    else:
        defaults = {"num_ctx": user_num_ctx or 2048, "ollama_env": {}}

    # Start from auto-tuned defaults, layer user values on top (user wins).
    resolved_env = {**defaults["ollama_env"]}
    for key in _OLLAMA_ENV_MAP:
        if key in user_env and not _is_auto(user_env[key]):
            resolved_env[key] = user_env[key]

    resolved_num_ctx = (
        defaults["num_ctx"] if _is_auto(user_num_ctx) else user_num_ctx
    )

    return {
        "num_ctx": int(resolved_num_ctx),
        "ollama_env": resolved_env,
        "hardware": hardware,
        "auto_tune": auto_tune,
        "tier": _vram_tier(hardware["gpu_vram_gb"]),
    }


def apply_ollama_env(ollama_env: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Export Ollama tuning env vars unless the user already set them.

    ``keep_alive`` → ``OLLAMA_KEEP_ALIVE``, ``kv_cache_type`` →
    ``OLLAMA_KV_CACHE_TYPE``, ``num_gpu`` → ``OLLAMA_NUM_GPU``.
    Returns the dict of variables that were actually set.
    """
    if not ollama_env:
        return {}

    exported: Dict[str, str] = {}
    for key, env_name in _OLLAMA_ENV_MAP.items():
        if key not in ollama_env or _is_auto(ollama_env[key]):
            continue
        if env_name in os.environ:
            continue
        os.environ[env_name] = str(ollama_env[key])
        exported[env_name] = os.environ[env_name]
    return exported


def reciprocal_rank_fusion(
    rankings: List[List[Any]], k: int = 60
) -> List[Tuple[Any, float]]:
    """Fuse several ranked id lists with Reciprocal Rank Fusion.

    Each input is an ordered list of ids (best first). A document's fused score
    is ``sum(1 / (k + rank))`` over the lists it appears in, where ``rank`` is
    its 0-based position in that list. The constant ``k`` damps the influence of
    top ranks so a single list cannot dominate the fusion.

    Args:
        rankings: List of ranked id lists from each retriever leg.
        k: RRF damping constant (typically 60).

    Returns:
        ``(doc_id, score)`` pairs sorted by fused score descending.
    """
    scores: Dict[Any, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class PerformanceMonitor:
    """Simple performance monitoring utility."""
    
    def __init__(self):
        self.metrics = {}
    
    def reset(self):
        """Reset all metrics."""
        self.metrics.clear()


# Global performance monitor instance
performance_monitor = PerformanceMonitor()
