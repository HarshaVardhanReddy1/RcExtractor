"""Application configuration powered by ``pydantic-settings``.

All runtime behaviour that can vary between environments is expressed here and
sourced from environment variables (or a local ``.env`` file). Nothing else in
the codebase reads ``os.environ`` directly — they depend on this typed object,
which is the Dependency Inversion Principle applied to configuration.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, HttpUrl, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.constants.enums import ExtractionMode, LogLevel, OCREngine


class Settings(BaseSettings):
    """Strongly-typed application settings.

    Attributes are populated from environment variables (case-insensitive) and
    validated at startup, so misconfiguration fails fast rather than at the
    first request.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Application metadata
    # ------------------------------------------------------------------ #
    app_name: str = Field(default="RC Extraction Service")
    app_version: str = Field(default="1.0.0")
    api_v1_prefix: str = Field(default="/api/v1")
    debug: bool = Field(default=False)

    # ------------------------------------------------------------------ #
    # Strategy / engine selection
    # ------------------------------------------------------------------ #
    extraction_mode: ExtractionMode = Field(
        default=ExtractionMode.OCR_LLM,
        description="Which extraction pipeline to activate.",
    )
    ocr_engine: OCREngine = Field(
        default=OCREngine.PADDLE,
        description="OCR engine used by the OCR_LLM pipeline.",
    )
    ocr_warmup_on_startup: bool = Field(
        default=True,
        description="Pre-initialise the OCR engine during startup so the first "
        "request avoids lazy model-loading latency.",
    )

    # ------------------------------------------------------------------ #
    # OpenRouter integration
    # ------------------------------------------------------------------ #
    openrouter_api_key: str = Field(
        default="",
        description="OpenRouter API key. Required for live extraction.",
    )
    openrouter_base_url: HttpUrl = Field(
        default=HttpUrl("https://openrouter.ai/api/v1"),
        description="Base URL of the OpenRouter API.",
    )
    chat_model: str = Field(
        default="openai/gpt-oss-120b",
        description="Chat/LLM model id used in OCR_LLM mode.",
    )
    vlm_model: str = Field(
        default="qwen/qwen2.5-vl-72b-instruct",
        description="Vision-language model id used in VLM mode.",
    )
    openrouter_referer: str = Field(
        default="https://github.com/rc-extractor",
        description="Sent as the HTTP-Referer header for OpenRouter analytics.",
    )
    openrouter_title: str = Field(
        default="RC Extraction Service",
        description="Sent as the X-Title header for OpenRouter analytics.",
    )

    # ------------------------------------------------------------------ #
    # Resilience tuning
    # ------------------------------------------------------------------ #
    request_timeout: float = Field(
        default=60.0, ge=1.0, description="Per-request timeout (seconds)."
    )
    max_retries: int = Field(
        default=3, ge=0, description="Retry attempts for transient failures."
    )
    retry_backoff_seconds: float = Field(
        default=1.0, ge=0.0, description="Base backoff for exponential retry."
    )
    max_concurrent_requests: int = Field(
        default=10,
        ge=1,
        description="Client-side concurrency cap (simple rate limiting).",
    )
    model_max_tokens: int = Field(
        default=1500,
        ge=256,
        description="Output token budget for extraction completions.",
    )
    model_json_retries: int = Field(
        default=2,
        ge=0,
        description="Extra attempts when a model returns unparseable JSON "
        "(useful with flaky free-tier models).",
    )
    model_force_json: bool = Field(
        default=True,
        description="Send response_format=json_object. Disable for models that "
        "do not support structured outputs (e.g. Google Gemma); the strict "
        "prompt and JSON-retry logic still enforce valid JSON.",
    )

    # ------------------------------------------------------------------ #
    # Upload limits
    # ------------------------------------------------------------------ #
    max_image_size_mb: float = Field(
        default=10.0, gt=0, description="Maximum accepted size per image (MB)."
    )
    allowed_image_types: tuple[str, ...] = Field(
        default=("image/jpeg", "image/png", "image/webp"),
        description="Accepted upload MIME types.",
    )

    # ------------------------------------------------------------------ #
    # Security / observability
    # ------------------------------------------------------------------ #
    api_key: str = Field(
        default="",
        description="If set, requests must present it via the X-API-Key header.",
    )
    log_level: LogLevel = Field(default=LogLevel.INFO)
    json_logs: bool = Field(
        default=True, description="Emit structured JSON logs when true."
    )

    @field_validator("openrouter_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: HttpUrl) -> HttpUrl:
        """Normalise the base URL so endpoint joining is predictable."""
        text = str(value).rstrip("/")
        return HttpUrl(text)

    @property
    def max_image_size_bytes(self) -> int:
        """Maximum accepted image size expressed in bytes."""
        return int(self.max_image_size_mb * 1024 * 1024)

    @property
    def openrouter_base_url_str(self) -> str:
        """Base URL as a plain string with no trailing slash."""
        return str(self.openrouter_base_url).rstrip("/")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide cached :class:`Settings` instance.

    The cache guarantees a single, immutable configuration object is shared
    everywhere, which is important for the dependency container.
    """

    return Settings()
