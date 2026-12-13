from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str
    protocol: str
    api_key: str
    base_url: str
    default_model: str | None = None
    timeout: float = 60.0
    headers: dict[str, str] = Field(default_factory=dict)
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_completion_tokens"
    api_version: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)
