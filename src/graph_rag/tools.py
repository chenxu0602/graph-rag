from _pydatetime import tzinfo
import os, sys
from datetime import datetime, timedelta, date, timezone
import asyncio, json
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from loguru import logger
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'
CUR_DIR = SRC_DIR / 'graph_rag'

sys.path += str(CUR_DIR),

from databases import (
    vector_search,
    hybrid_search,
    get_document,
    list_documents,
    get_document_chunks,
    search_knowledge_graph,
    get_entity_relationships,
    graph,
)

from providers import get_embedding_client, get_embedding_model
from models import ChunkResult, GraphSearchResult, DocumentMetadata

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


async def generate_embedding(
    text: str,
    dimensions: int) -> list[float]:

    try:
        embedding_client = await get_embedding_client()
        response = await embedding_client.embeddings.create(
            model=get_embedding_model(),
            input=text,
            dimensions=dimensions,
        )
    except Exception as e:
        logger.error(f'Failed to generate embedding for {text}: {e}')
        return []
    finally:
        await embedding_client.close()

    return response.data[0].embedding


class VectorSearchInput(BaseModel):
    query: str = Field(..., description='Search Query')
    limit: int = Field(default=10, description='Maximum number of results')
    dim: int = Field(default=1024, description='Embedding dimensions')


class GraphSearchInput(BaseModel):
    query: str = Field(..., description='Search Query')


class HybridSearchInput(BaseModel):
    query: str = Field(..., description='Search Query')
    limit: int = Field(default=10, description='Maximum number of results')
    dim: int = Field(default=1024, description='Embedding dimensions')
    text_weight: float = Field(default=0.3, description='Weight for text similarity (0-1)')


class DocumentInput(BaseModel):
    document_id: str = Field(..., description='Document ID to retrieve')


class DocumentListInput(BaseModel):
    limit: int = Field(default=20, description='Maximum number of documents')
    offset: int = Field(default=0, description='Number of documents to skip')


class EntityRelationshipInput(BaseModel):
    entity_name: str = Field(..., description='Name of the entity')
    depth: int = Field(default=2, description='Maximum traversal depth')


class EntityTimelineInput(BaseModel):
    entity_name: str = Field(..., description='Name of the entity')
    start_date: str | None = Field(None, description='Start date (YYYY-MM-DD)')
    end_date: str | None = Field(None, description='End date (YYYY-MM-DD)')



async def vector_search_tool(
    input_data: VectorSearchInput,
) -> list[ChunkResult]:

    try:
        embedding = await generate_embedding(input_data.query, input_data.dim)
        results = await vector_search(embedding, input_data.limit, input_data.dim)
    except Exception as e:
        logger.error(f'Vector search failed: {e}')
        return []

    return [
        ChunkResult(
            chunk_id=str(result['chunk_id']),
            document_id=str(result['document_id']),
            content=result['content'],
            similarity=result['similarity'],
            metadata=result['metadata'],
            document_title=result['document_title'],
            document_source=result['document_source'],
        )
        for result in results   
    ]


async def graph_search_tool(
    input_data: GraphSearchInput,
) -> list[GraphSearchResult]:

    try:
        results = await search_knowledge_graph(input_data.query) 
    except Exception as e:
        logger.error(f'Graph search failed: {e}')
        return []

    return [
        GraphSearchResult(
            fact=result['fact'],
            uuid=result['uuid'],
            valid_at=result.get('valid_at'),
            invalid_at=result.get('invalid_at'),
            source_node_uuid=result.get('source_node_uuid'),
        ) for result in results
    ]


async def hybrid_search_tool(input_data: HybridSearchInput) -> list[ChunkResult]:

    try:
        embedding = await generate_embedding(input_data.query, input_data.dim)
        results = await hybrid_search(
            embedding=embedding, 
            query_text=input_data.query, 
            limit=input_data.limit, 
            dim=input_data.dim,
            text_weight=input_data.text_weight,
        )
    except Exception as e:
        logger.error(f'Hybrid search failed: {e}')
        return []

    return [
        ChunkResult(
            chunk_id=str(result['chunk_id']),
            document_id=str(result['document_id']),
            content=result['content'],
            similarity=result['similarity'],
            metadata=result['metadata'] if isinstance(result['metadata'], dict) else json.loads(result['metadata']),
            document_title=result['document_title'],
            document_source=result['document_source'],
        )
        for result in results
    ]


async def get_document_tool(input_data: DocumentInput) -> dict | None:

    try:
        document = await get_document(input_data.document_id)
    except Exception as e:
        logger.error(f'Get document failed: {e}')
        return None

    if document:
        chunks = await get_document_chunks(input_data.document_id)
        document['chunks'] = chunks

    return document


async def list_documents_tool(input_data: DocumentListInput) -> list[DocumentMetadata]:

    try:
        documents = await list_documents(
            limit=input_data.limit,
            offset=input_data.offset,
        )
    except Exception as e:
        logger.error(f'List documents failed: {e}')
        return []

    return [
        DocumentMetadata(
            document_id=doc['id'],
            title=doc['title'],
            source=doc['source'],
            metadata=doc['metadata'],
            created_at=datetime.fromisoformat(doc['created_at']).replace(tzinfo=timezone.utc),
            updated_at=datetime.fromisoformat(doc['updated_at']).replace(tzinfo=timezone.utc),
            chunk_count=doc.get('chunk_count', 0),
        )
        for doc in documents
    ]


async def get_entity_relationship_tool(
    input_data: EntityRelationshipInput,
) -> dict:

    try:
        results = await get_entity_relationships(input_data.entity_name, input_data.depth)
    except Exception as e:
        logger.error(f'Get entity relationship failed: {e}')
        return {
            'central_entity': input_data.entity_name,
            'related_entities': [],
            'relationships': [],
            'depth': input_data.depth,
            'error': str(e),
        }

    return results


async def get_entity_timeline_tool(
    input_data: EntityTimelineInput,
) -> list[dict]:

    start_date, end_date = None, None
    if input_data.start_date:
        start_date = datetime.fromisoformat(input_data.start_date).replace(tzinfo=timezone.utc)
    if input_data.end_date:
        end_date = datetime.fromisoformat(input_data.end_date).replace(tzinfo=timezone.utc)

    try:
        timeline = await graph.get_entity_timeline(
            entity_name=input_data.entity_name, 
            start_date=start_date, 
            end_date=end_date,
        )
    except Exception as e:
        logger.error(f'Get entity timeline failed: {e}')
        return []

    return timeline


async def perform_comprehensive_search(
    query: str,
    use_vector: bool = True,
    use_graph: bool = True,
    limit: int = 10,
    dim: int = 1024,
) -> dict:

    results = {
        'query':          query,
        'vector_results': [],
        'graph_results':  [],
        'total_results':  0,
    }

    tasks = []

    if use_vector:
        tasks += vector_search_tool(
            VectorSearchInput(
                query=query, 
                limit=limit, 
                dim=dim,
            )
        ),

    if use_graph:
        tasks += graph_search_tool(GraphSearchInput(query=query)),

    if tasks:
        search_results = await asyncio.gather(*tasks, return_exceptions=True)

        if use_vector and not isinstance(search_results[0], Exception):
            results['vector_results'] = search_results[0]

            if use_graph:
                graph_idx = 1 if use_vector else 0
                if not isinstance(search_results[graph_idx], Exception):
                    results['graph_results'] = search_results[graph_idx]

    results['total_results'] = len(results['vector_results']) + len(results['graph_results'])

    return results  
        
