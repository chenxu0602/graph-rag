from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, Field, ConfigDict, field_validator
from enum import Enum
from typing import Literal


class MessageRole(str, Enum):
    """Message role enumeration."""
    USER = 'user'
    ASSISTANT = 'assistant'
    SYSTEM = 'system'


class SearchType(str, Enum):
    """Search type enumeration."""
    VECTOR = 'vector'
    HYBRID = 'hybrid'
    GRAPH = 'graph'


# Request Models
class ChatRequest(BaseModel):
    message:                str = Field(..., description='User message')
    session_id:             str | None = Field(None, description='Session ID for conversation continuity')
    user_id:                str | None = Field(None, description='User identifier')
    metadata:               dict = Field(default={}, description='Additional metadata')
    search_type:            SearchType = Field(default=SearchType.HYBRID, description='Type of search to perform')

    model_config = ConfigDict(use_enum_values=True)


class SearchRequest(BaseModel):
    query:                  str = Field(..., description='Search Query')
    search_type:            SearchType = Field(default=SearchType.HYBRID, description='Type of search to perform')
    limit:                  int = Field(default=10, description='Maximum number of results')
    dim:                    int = Field(default=1024, description='Embedding dimensions')
    filters:                dict = Field(default_factory=dict, description='Search filters')

    model_config = ConfigDict(use_enum_values=True)


class DocumentMetadata(BaseModel):
    id:                     str 
    title:                  str
    source:                 str
    metadata:               dict = Field(default_factory=dict)
    created_at:             datetime
    updated_at:             datetime
    chunk_count:            int | None = None


class ChunkResult(BaseModel):
    chunk_id:               str
    document_id:            str
    content:                str
    similarity:             float
    metadata:               dict = Field(default_factory=dict)
    document_title:         str
    document_source:        str

    @field_validator('similarity')
    @classmethod
    def validate_similarity(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class GraphSearchResult(BaseModel):
    fact:                   str
    uuid:                   str
    valid_at:               str | None = None
    invalid_at:             str | None = None
    source_node_uuid:       str | None = None


class EntityRelationship(BaseModel):
    from_entity:            str
    to_entity:              str
    relationship:           str
    metadata:               dict = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results:                list[ChunkResult] = Field(default_factory=list)
    graph_results:          list[GraphSearchResult] = Field(default_factory=list)
    total_results:          int = 0
    search_type:            SearchType
    query_time_ms:          float


class ToolCall(BaseModel):
    tool_name:              str
    args:                   dict = Field(default_factory=dict)
    tool_call_id:           str | None = None


class ChatResponse(BaseModel):
    message:                str
    session_id:             str
    sources:                list[DocumentMetadata] = Field(default_factory=list)
    tools_used:             list[ToolCall] = Field(default_factory=list)
    metadata:               dict = Field(default_factory=dict)


class StreamDelta(BaseModel):
    content:                str
    delta_type:             Literal['text', 'tool_call', 'end'] = 'text'
    metadata:               dict = Field(default_factory=dict)


class Document(BaseModel):
    id:                     str | None = None
    title:                  str
    source:                 str
    content:                str
    metadata:               dict = Field(default_factory=dict)
    created_at:             datetime | None = None
    updated_at:             datetime | None = None


class Chunk(BaseModel):
    id:                     str | None = None
    document_id:            str
    content:                str
    embedding:              list[float] | None = None
    chunk_index:            int
    metadata:               dict = Field(default_factory=dict)
    token_count:            int | None = None
    created_at:             datetime | None = None

    @field_validator('embedding')
    @classmethod
    def validate_embedding(cls, v: list[float] | None) -> list[float] | None:
        if v is not None and len(v) != 1024:
            raise ValueError('Embedding must be a list of 1024 floats')
        return v


class Session(BaseModel):
    id:                     str | None = None
    user_id:                str | None = None
    metadata:               dict = Field(default_factory=dict)
    created_at:             datetime | None = None
    updated_at:             datetime | None = None
    expires_at:             datetime | None = None


class Message(BaseModel):
    id:                     str | None = None
    session_id:             str 
    role:                   MessageRole
    content:                str
    metadata:               dict = Field(default_factory=dict)
    created_at:             datetime

    model_config = ConfigDict(use_enum_values=True)


class AgentDependencies(BaseModel):
    session_id:             str
    database_url:           str | None = None
    neo4j_uri:              str | None = None
    openai_api_key:         str | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


class AgentContext(BaseModel):
    session_id:             str
    messages:               list[Message] = Field(default_factory=list)
    tool_calls:             list[ToolCall] = Field(default_factory=list)
    search_results:         list[ChunkResult] = Field(default_factory=list)
    graph_results:          list[GraphSearchResult] = Field(default_factory=list)
    metadata:               dict = Field(default_factory=dict)


class IngestionConfig(BaseModel):
    chunk_size:             int = Field(default=500, ge=100, le=2000)
    chunk_overlap:          int = Field(default=100, ge=0, le=200)
    max_chunk_size:         int = Field(default=1000, ge=500, le=5000)
    use_semantic_chunking:  bool = True
    extract_entities:       bool = True
    skip_graph_building:    bool = Field(default=False, description='Skip graph building for faster ingestion')

    @field_validator('chunk_overlap')
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get('chunk_size', 500)
        if v >= chunk_size:
            raise ValueError(f'chunk_overlap {{v}} must be less than chunk_size {chunk_size}')
        return v


class IngestionResult(BaseModel):
    document_id:            str
    title:                  str
    chunks_created:         int
    entities_extracted:     int
    relationships_created:   int
    processing_time_ms:     float
    errors:                 list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error:                  str
    error_type:             str
    details:                dict | None = None
    request_id:             str | None = None


class HealthStatus(BaseModel):
    status:                 Literal['healthy', 'degraded', 'unhealthy']
    database:               bool
    graph_database:         bool
    llm_connection:         bool
    version:                str
    timestamp:              datetime


class DocumentFilter(BaseModel):
    metadata:               dict | None = None
    created_after:          datetime | None = None
    created_before:         datetime | None = None