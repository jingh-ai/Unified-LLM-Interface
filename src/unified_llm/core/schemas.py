from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from unified_llm.core.enums import EventType, FinishReason, Role


class SchemaModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class TextBlock(SchemaModel):
    type: Literal["text"] = "text"
    text: str


class ImageSource(SchemaModel):
    type: Literal["url", "base64"]
    url: str | None = None
    data: str | None = None
    media_type: str | None = None


class ImageBlock(SchemaModel):
    type: Literal["image"] = "image"
    source: ImageSource
    alt: str | None = None


class DocumentSource(SchemaModel):
    type: Literal["url", "base64"]
    url: str | None = None
    data: str | None = None
    media_type: str | None = None


class DocumentBlock(SchemaModel):
    type: Literal["document"] = "document"
    source: DocumentSource
    filename: str | None = None
    title: str | None = None


class AudioBlock(SchemaModel):
    type: Literal["audio"] = "audio"
    source: ImageSource
    media_type: str | None = None
    direction: Literal["input", "output"] = "input"
    transcript: str | None = None


class VideoFrame(SchemaModel):
    timestamp: float
    image: ImageBlock


class VideoBlock(SchemaModel):
    type: Literal["video"] = "video"
    frames: list[VideoFrame]


class ToolUseBlock(SchemaModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(SchemaModel):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str | list[Any]
    is_error: bool = False


class ThinkingBlock(SchemaModel):
    type: Literal["thinking"] = "thinking"
    text: str
    signature: str | None = None
    redacted: bool = False


class RefusalBlock(SchemaModel):
    type: Literal["refusal"] = "refusal"
    text: str


ContentBlock = Annotated[
    TextBlock
    | ImageBlock
    | DocumentBlock
    | AudioBlock
    | VideoBlock
    | ToolUseBlock
    | ToolResultBlock
    | ThinkingBlock
    | RefusalBlock,
    Field(discriminator="type"),
]


class Message(SchemaModel):
    role: Role
    content: list[ContentBlock] = Field(default_factory=list)
    name: str | None = None
    tool_call_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def normalize_content(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("content"), str):
            value = {**value, "content": [{"type": "text", "text": value["content"]}]}
        return value

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))


class ToolDefinition(SchemaModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    strict: bool | None = None


class Usage(SchemaModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    raw: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def populate_total(self) -> Usage:
        if not self.total_tokens:
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


class LLMRequest(SchemaModel):
    model: str | None = None
    messages: list[Message]
    tools: list[ToolDefinition] = Field(default_factory=list)
    tool_choice: str | dict[str, Any] | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop_sequences: list[str] | None = None
    response_format: dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    stream: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    extra_params: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(SchemaModel):
    id: str | None = None
    model: str
    output: list[Message] = Field(default_factory=list)
    finish_reason: FinishReason = FinishReason.UNKNOWN
    usage: Usage | None = None
    provider: str | None = None
    protocol: str | None = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | None = None

    @property
    def output_text(self) -> str:
        return "".join(message.text for message in self.output)


class LLMEvent(SchemaModel):
    type: EventType
    sequence: int = 0
    message_id: str | None = None
    text: str | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_index: int | None = None
    arguments_delta: str | None = None
    usage: Usage | None = None
    finish_reason: FinishReason | None = None
    error: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class ModelCapabilities(SchemaModel):
    text_input: bool | None = None
    text_output: bool | None = None
    image_input: bool | None = None
    document_input: bool | None = None
    audio_input: bool | None = None
    audio_output: bool | None = None
    video_input: bool | None = None
    tool_calling: bool | None = None
    structured_output: bool | None = None
    streaming: bool | None = None
    reasoning: bool | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)
