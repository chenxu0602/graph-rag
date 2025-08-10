import os, sys
from typing import AsyncGenerator, Generator
from datetime import datetime, date, timedelta, timezone
import asyncio, json, uuid
from dotenv import load_dotenv
from loguru import logger
from dataclasses import dataclass
from pydantic_ai import Agent, RunContext
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'
CUR_DIR = SRC_DIR / 'graph_rag'
sys.path += str(CUR_DIR),

from prompts import CRYPTO_PROMPT

load_dotenv(ROOT_DIR / '.env')


logger.remove()

logger.add(
    sink=sys.stdout,
    format='<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | '
           '<level>{level}</level> | '
           '<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | '
           '<level>{message}</level>',
    level='INFO',
)

from providers import get_llm_model
from tools import (
    vector_search_tool,
    graph_search_tool,
    hybrid_search_tool,
    get_document_tool,
    list_documents_tool,
    get_entity_relationship_tool,
    get_entity_timeline_tool,
    VectorSearchInput,
    GraphSearchInput,
    HybridSearchInput,
    DocumentInput,
    DocumentListInput,
    EntityRelationshipInput,
    EntityTimelineInput,
)


@dataclass
class AgentDependencies:
    session_id:           str
    user_id:              str | None = None
    search_preference:    dict | None = None

    def _post_int__(self):
        if self.search_preference is None:
            self.search_preference = {
                'vector_search': True,
                'graph_serch': True,
                'default_limit': 10,
            }


rag_agent: Agent[AgentDependencies, str] = Agent(
    get_llm_model(),
    deps_type=AgentDependencies,
    system_prompt=CRYPTO_PROMPT,
)


@rag_agent.tool
async def vector_search(
    ctx: RunContext[AgentDependencies],
    query: str,
    limit: int = 10,
    dim: int = 1024,
) -> list[dict]:

    input_data = VectorSearchInput(
        query=query,
        limit=limit,
        dim=dim,
    )

    results = await vector_search_tool(input_data)

    return [
        {
            'content':              result.content,
            'similarity':           result.similarity,
            'document_title':       result.document_title,
            'document_source':      result.document_source,
            'chunk_id':             result.chunk_id,
        }
        for result in results
    ]


@rag_agent.tool
async def graph_search(
    ctx: RunContext[AgentDependencies],
    query: str,
) -> list[dict]:

    input_data = GraphSearchInput(query=query)

    results = await graph_search_tool(input_data)

    return [
        {
            'fact':                 result.fact,
            'uuid':                 result.uuid,
            'valid_at':             result.valid_at,
            'invalid_at':           result.invalid_at,
            'source_node_uuid':     result.source_node_uuid,
        }
        for result in results
    ]


@rag_agent.tool
async def hybrid_search(
    ctx: RunContext[AgentDependencies],
    query: str,
    limit: int = 10,
    dim: int = 1024,
    text_weight: float = 0.3,
) -> list[dict]:

    input_data = HybridSearchInput(
        query=query,
        limit=limit,
        dim=dim,
        text_weight=text_weight,
    )

    results = await hybrid_search_tool(input_data)

    return [
        {
            'content':              result.content,
            'similarity':           result.similarity,
            'document_title':       result.document_title,
            'document_source':      result.document_source,
            'chunk_id':             result.chunk_id,
        }
        for result in results
    ]
        

@rag_agent.tool
async def get_document(
    ctx: RunContext[AgentDependencies],
    document_id: str,
) -> dict | None:

    input_data = DocumentInput(document_id=document_id)

    document = await get_document_tool(input_data)

    return {
        'id':              document['id'],
        'title':           document['title'],
        'source':          document['source'],
        'content':         document['content'],
        'chunk_count':     len(document.get('chunks', [])),
        'created_at':      document['created_at'],
    } if document else None


@rag_agent.tool
async def list_documents(
    ctx: RunContext[AgentDependencies],
    limit: int = 10,
    offset: int = 0,
) -> list[dict]:

    input_data = DocumentListInput(limit=limit, offset=offset)

    documents = await list_documents_tool(input_data)

    return [
        {
            'id':              doc.id,
            'title':           doc.title,
            'source':          doc.source,
            'chunk_count':     doc.chunk_count,
            'created_at':      doc.created_at.isoformat(),
        }
        for doc in documents
    ]
    

@rag_agent.tool
async def get_entity_relationships(
    ctx: RunContext[AgentDependencies],
    entity_name: str,
    depth: int = 2,
) -> dict:

    input_data = EntityRelationshipInput(
        entity_name=entity_name,
        depth=depth,
    )

    return await get_entity_relationship_tool(input_data)


@rag_agent.tool
async def get_entity_timeline(
    ctx: RunContext[AgentDependencies],
    entity_name: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict]:

    input_data = EntityTimelineInput(
        entity_name=entity_name,
        start_date=start_date,
        end_date=end_date,
    )

    return await get_entity_timeline_tool(input_data)