"""Settings from environment variables (12-factor). Nothing secret has a default."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:8001/v1"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "mock-rules-1"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "not-needed"))
    core_api_url: str = field(default_factory=lambda: os.getenv("CORE_API_URL", "http://localhost:8002"))
    qdrant_url: str | None = field(default_factory=lambda: os.getenv("QDRANT_URL") or None)  # None = embedded in-memory
    qdrant_collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "kb"))
    bootstrap_corpus: bool = field(default_factory=lambda: os.getenv("BOOTSTRAP_CORPUS", "1") == "1")
    # {"<bearer token>": {"customer_id": "C-1", "role": "customer"}}; supplied from a Secret, never baked into the image
    api_tokens: dict[str, dict[str, str]] = field(default_factory=lambda: json.loads(os.getenv("API_TOKENS", "{}")))
