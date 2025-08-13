import os, sys
import numpy as np
import pandas as pd
import numpy.typing as npt
from datetime import date, datetime, timedelta, timezone
from dotenv import load_dotenv
from loguru import logger
import asyncio, json
from contextlib import asynccontextmanager
import clickhouse_connect
from clickhouse_connect.driver import Client
from clickhouse_connect.driver.asyncclient import AsyncClient
from pathlib import Path
import uuid, hashlib
from typing import AsyncGenerator, Generator


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'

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


async def get_ck_async_client() -> AsyncClient:

    try:
        client = await clickhouse_connect.create_async_client(

            host=os.environ.get('CLICKHOUSE_HOST', 'localhost'),
            port=int(os.environ.get('CLICKHOUSE_PORT', 8123)),
            user=os.environ.get('CLICKHOUSE_USER', 'admin'),
        )
    except Exception as e:
        logger.error(f"Failed to connect to ClickHouse: {e}")
        raise e

    return client


def get_ck_client() -> Client:

    try:
        client = clickhouse_connect.get_client(
            host=os.environ.get('CLICKHOUSE_HOST', 'localhost'),
            port=int(os.environ.get('CLICKHOUSE_PORT', 8123)),
            user=os.environ.get('CLICKHOUSE_USER', 'admin'),
        )
    except Exception as e:
        logger.error(f"Failed to connect to ClickHouse: {e}")
        raise e

    return client


async def test_clickhouse_connection() -> bool:

    _ck: AsyncClient = await get_ck_async_client()

    try:
        await _ck.command('SELECT 1')
    except Exception as e:
        logger.error(f'Failed to connect to ClickHouse: {e}')
        return False
    finally:
        await _ck.close()

    return True


def create_sessions_table() -> bool:

    db, table = 'llm', 'sessions'
    _ck = get_ck_client()

    create_query = f"""
        CREATE TABLE {db}.{table} (
            id             UUID DEFAULT generateUUIDv4(),
            user_id        String,
            metadata       String DEFAULT '{{}}',
            created_at     DateTime64(3, 'UTC') DEFAULT now(),
            updated_at     DateTime64(3, 'UTC') DEFAULT now(),
            expires_at     DateTime64(3, 'UTC')
        )
        ENGINE = MergeTree
        ORDER BY id
    """

    try:
        _ck.command(f'DROP TABLE IF EXISTS {db}.{table}')
        _ck.command(create_query)
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_sessions_user_id user_id TYPE set(0) GRANULARITY 1')
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_sessions_expires_at expires_at TYPE minmax GRANULARITY 1')
    except Exception as e:
        logger.error(f'Failed to create {db}.{table}: {e}')
        return False
    finally: 
        _ck.close()

    logger.info(f'Successfully in creating table {db}.{table}')
    return True
        

def create_documents_table() -> bool:

    db, table = 'llm', 'documents'
    _ck = get_ck_client()

    create_query = f"""
        CREATE TABLE {db}.{table} (
            id             UUID DEFAULT generateUUIDv4(),
            title          String,
            source         String,
            content        String,
            metadata       String DEFAULT '{{}}',
            created_at     DateTime64(3, 'UTC') DEFAULT now(),
            updated_at     DateTime64(3, 'UTC') DEFAULT now()
        )
        ENGINE = MergeTree
        ORDER BY id
    """

    try:
        _ck.command(f'DROP TABLE IF EXISTS {db}.{table}')
        _ck.command(create_query)
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_documents_metadata metadata TYPE tokenbf_v1(1024, 3, 1) GRANULARITY 1')
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_documents_created_at created_at TYPE minmax GRANULARITY 1')
    except Exception as e:
        logger.error(f'Failed to create {db}.{table}: {e}')
        return False
    finally: 
        _ck.close()

    logger.info(f'Successfully in creating table {db}.{table}')
    return True
        

def create_chunks_table() -> bool:

    db, table = 'llm', 'chunks'
    _ck = get_ck_client()

    create_query = f"""
        CREATE TABLE {db}.{table} (
            id             UUID DEFAULT generateUUIDv4(),
            document_id    UUID,
            content        String,
            embedding      Array(Float32),
            chunk_index    Int32,
            metadata       String DEFAULT '{{}}',
            token_count    Int32,
            created_at     DateTime64(3, 'UTC') DEFAULT now()
        )
        ENGINE = MergeTree
        ORDER BY id
    """

    try:
        _ck.command(f'DROP TABLE IF EXISTS {db}.{table}')
        _ck.command(create_query)
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_chunks_document_id document_id TYPE set(0) GRANULARITY 1')
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_chunks_chunk_index (document_id, chunk_index) TYPE set(0) GRANULARITY 1')
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_chunks_content content TYPE tokenbf_v1(1024, 3, 1) GRANULARITY 1')
    except Exception as e:
        logger.error(f'Failed to create {db}.{table}: {e}')
        return False
    finally: 
        _ck.close()

    logger.info(f'Successfully in creating table {db}.{table}')
    return True
        

def create_messages_table() -> bool:

    db, table = 'llm', 'messages'
    _ck = get_ck_client()

    create_query = f"""
        CREATE TABLE {db}.{table} (
            id             UUID DEFAULT generateUUIDv4(),
            session_id     UUID,
            role           String,
            content        String,
            metadata       String DEFAULT '{{}}',
            created_at     DateTime64(3, 'UTC') DEFAULT now()
        )
        ENGINE = MergeTree
        ORDER BY id
    """

    try:
        _ck.command(f'DROP TABLE IF EXISTS {db}.{table}')
        _ck.command(create_query)
        _ck.command(f'ALTER TABLE {db}.{table} ADD INDEX idx_messages_session_id (session_id, created_at) TYPE set(0) GRANULARITY 1')
    except Exception as e:
        logger.error(f'Failed to create {db}.{table}: {e}')
        return False
    finally: 
        _ck.close()

    logger.info(f'Successfully in creating table {db}.{table}')
    return True


async def get_session(session_id: str) -> dict | None:

    _ck: AsyncClient = await get_ck_async_client()

    query = f"""
        SELECT id, user_id, metadata, created_at, updated_at, expires_at
        FROM llm.sessions
        WHERE id = '{session_id}'
        AND (expires_at IS NULL OR expires_at > now())
        LIMIT 1
    """

    result = await _ck.query(query)
    rows = result.named_results()

    row = next(iter(rows), None)

    return row if row is None else {
        'id':           row['id'],
        'user_id':      row['user_id'],
        'metadata':     json.loads(row['metadata']) if row['metadata'] else {},
        'created_at':   row['created_at'].isoformat() if row['created_at'] else None,
        'updated_at':   row['updated_at'].isoformat() if row['updated_at'] else None,
        'created_at':   row['expires_at'].isoformat() if row['expires_at'] else None,
    }


async def create_session(
    user_id: str | None = None,
    metadata: dict | None = None,
    timeout_minutes: int = 60,
) -> str:

    _ck: AsyncClient = await get_ck_async_client()

    session_id = str(uuid.uuid4())
    expired_at = datetime.utcnow() + timedelta(minutes=timeout_minutes)
    metadata_str = json.dumps(metadata or {}) 
    expires_at_str = expired_at.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

    try:
        await _ck.insert(
            table='llm.sessions',
            data=[(session_id, user_id, metadata_str, expires_at_str)],
            column_names=['id', 'user_id', 'metadata', 'expires_at'],
        )
    except Exception as e:
        logger.error(f'Failed to create session {session_id}: {e}')
    finally:
        await _ck.close()

    return session_id


async def update_session(session_id: str, metadata: dict | None) -> bool:
    
    _ck: AsyncClient = await get_ck_async_client()

    query = f"""
        SELECT metadata FROM llm.sessions WHERE id = '{session_id}'
        AND (expires_at IS NULL OR expires_at > now())
        LIMIT 1
    """

    result = await _ck.query(query)
    rows = result.named_results()

    row = next(iter(rows), None)

    if not row: 
        logger.error(f'Session {session_id} not found or expired!')
        return False

    current_metadata = json.loads(row['metadata']) if row['metadata'] else {}
    merged_metadata = {**current_metadata, **(metadata or {})}
    merged_metadata_str = json.dumps(merged_metadata)

    update_query = f"""
        ALTER TABLE llm.sessions UPDATE metadata = '{merged_metadata_str}', updated_at = now()
        WHERE id = '{session_id}'
        AND (expires_at IS NULL OR expires_at > now())
    """

    try:
        await _ck.command(update_query)
    except Exception as e:
        logger.error(f'Error in updating session {session_id}!')
    finally:
        await _ck.close()

    return True


def generate_uuid_from_message(message: str) -> str:

    hash_bytes = hashlib.sha256(message.encode('utf-8')).digest()
    return str(uuid.UUID(bytes=hash_bytes[:16]))


async def add_message(
    session_id: str,
    role: str,
    content: str,
    metadata: dict | None = None,
) -> str:

    _ck: AsyncClient = await get_ck_async_client()

    message_id = generate_uuid_from_message(f'{role}:{content}')

    try:
        await _ck.insert(
            table='llm.messages',
            data=[(message_id, session_id, role, content, json.dumps(metadata or {}))],
            column_names=['id', 'session_id', 'role', 'content', 'metadata'],
        )
    except Exception as e:
        logger.error(f'Failed to add message: {e}')
    finally:
        await _ck.close()

    return message_id


async def get_session_messages(session_id: str, limit: int = 0) -> list[dict]:

    _ck: AsyncClient = await get_ck_async_client()

    query = f"""
        SELECT id, role, content, metadata, created_at
        FROM llm.messages
        WHERE session_id = '{session_id}'
        ORDER BY created_at ASC
    """

    if limit > 0:
        query += f' LIMIT {limit}'


    try:
        result = await _ck.query(query)
    except Exception as e:
        logger.error(f'Failed to get session {session_id} messages: {e}')
        return []
    finally:
        await _ck.close()

    rows = result.named_results()
    return [
        {
            'id':           row['id'],
            'role':         row['role'],
            'content':      row['content'],
            'metadata':     json.loads(row['metadata']) if row['metadata'] else {},
            'created_at':   row['created_at'].isoformat() if row['created_at'] else None,
        } for row in rows
    ]


async def get_document(document_id: str) -> dict | None:

    _ck: AsyncClient = await get_ck_async_client()

    query = f"""
        SELECT id, title, source, content, metadata, created_at, updated_at
        FROM llm.documents
        WHERE id = '{document_id}'
        LIMIT 1
    """

    try:
        result = await _ck.query(query)
    except Exception as e:
        logger.error(f'Failed to get document {document_id}: {e}')
        return None
    finally:
        await _ck.close()

    rows = result.named_results()

    row = next(iter(rows), None)

    return {
        'id':           row['id'],
        'title':        row['title'],
        'source':       row['source'],
        'content':      row['content'],
        'metadata':     json.loads(row['metadata']) if row['metadata'] else {},
        'created_at':   row['created_at'].isoformat() if row['created_at'] else None,
        'updated_at':   row['updated_at'].isoformat() if row['updated_at'] else None,
    } if row is not None else None


async def list_documents(
    limit: int = 100,
    offset: int = 0,
    metadata_filter: dict | None = None,
) -> list[dict]:

    _ck: AsyncClient = await get_ck_async_client()

    query = f"""
        SELECT d.id, d.title, d.source, d.metadata, d.created_at, d.updated_at, COUNT(c.id) AS chunk_count
        FROM llm.documents d LFET JOIN llm.chunks c ON d.id = c.document_id
    """

    conditions = []

    if metadata_filter is not None:
        for k, v in metadata_filter.items():
            conditions += f"JSON_VALUE(d.metadata, '$.{k}') = '{v}'",

    if conditions:
        query += ' WHERE ' + ' AND '.join(conditions)

    query += f"""
        GROUP BY d.id, d.title, d.source, d.metadata, d.created_at, d.updated_at
        ORDER BY d.created_at DESC
        LIMIT {limit} OFFSET {offset}
    """

    try:
        reusult = await _ck.query(query)
    except Exception as e:
        logger.error(f'Failed to list documents: {e}')
        return []
    finally:
        await _ck.close()

    rows = reusult.named_results()

    return [
        {
            'id':           row['id'],
            'title':        row['title'],
            'source':       row['source'],
            'metadata':     json.loads(row['metadata']) if row['metadata'] else {},
            'created_at':   row['created_at'].isoformat() if row['created_at'] else None,
            'updated_at':   row['updated_at'].isoformat() if row['updated_at'] else None,
            'chunk_count':  row['chunk_count'],
        } for row in rows
    ]


async def vector_search(
    embedding: list[float] | npt.NDArray[np.floating],
    limit: int = 10,
    emb_size: int = 1024,
) -> list[dict]:

    _ck: AsyncClient = await get_ck_async_client()

    if isinstance(embedding, np.ndarray):
        embedding = embedding.tolist()

    assert len(embedding) == emb_size, f'Expected embedding of size {emb_size}, but got {len(embedding)}'

    embedding_literal = '[' + ','.join(map(lambda x: f'{x:.8f}', embedding)) + ']'

    similarity_expr = f'1 - cosineDistance(c.embedding, {embedding_literal})'

    query = f"""
        SELECT 
            c.id AS chunk_id,
            c.document_id,
            c.content,
            {similarity_expr} AS similarity,
            c.metadata,
            d.title AS document_title,
            d.source AS document_source
        FROM llm.chunks c
        JOIN llm.documents d ON c.document_id = d.id
        WHERE c.embedding IS NOT NULL
        ORDER BY similarity DESC
    """

    if limit > 0:
        query += f' LIMIT {limit}'

    try:
        result = await _ck.query(query)
    except Exception as e:
        logger.error(f'Failed to vector search: {e}')
        return []
    finally:
        await _ck.close()

    rows = result.named_results()

    return [
        {
            'chunk_id':         row['chunk_id'],
            'document_id':      row['document_id'],
            'content':          row['content'],
            'similarity':       row['similarity'],
            'metadata':         json.loads(row['metadata']) if row['metadata'] else {},
            'document_title':   row['document_title'],
            'document_source':  row['document_source'],
        } for row in rows
    ]


async def text_search(query_text: str) -> list[dict]:

    _ck: AsyncClient = await get_ck_async_client()

    query = f"""
        SELECT
            c.id AS chunk_id,
            c.document_id,
            c.content,
            1.0 AS similarity,
            c.metadata,
            d.title AS document_title,
            d.source AS document_source
        FROM llm.chunks c
        JOIN llm.documents d ON c.document_id = d.id
        WHERE positionCaseInsensitive(c.content, {{query_text:String}}) > 0
    """

    try:
        result = await _ck.query(query, parameters={'query_text': query_text})
    except Exception as e:
        logger.error(f'Failed to do text search for {query}: {e}')
        return []
    finally:
        await _ck.close()

    rows = result.named_results()

    return [
        {
            'chunk_id':         row['chunk_id'],
            'document_id':      row['document_id'],
            'content':          row['content'],
            'similarity':       row['similarity'],
            'metadata':         json.loads(row['metadata']) if row['metadata'] else {},
            'document_title':   row['document_title'],
            'document_source':  row['document_source'],
        } for row in rows
    ]
    

async def hybrid_search(
    embedding: list[float] | npt.NDArray[np.floating],
    query_text: str,
    limit: int = 10,
    dim: int = 1024,
    text_weight: float = 0.3,
) -> list[dict]:

    _ck: AsyncClient = await get_ck_async_client()

    vectors = await vector_search(embedding, 0, dim)
    texts = await text_search(query_text)

    vector_dict = {row['chunk_id']: row for row in vectors}
    text_dict = {row['chunk_id']: row for row in texts}
    all_chunk_ids = set(vector_dict.keys()) | set(text_dict.keys())

    combined = []

    for chunk_id in all_chunk_ids:
        v = vector_dict.get(chunk_id)
        t = text_dict.get(chunk_id)

        if v is None and t is None:
            continue

        v_similarity = v['similarity'] if v else 0.0
        t_similarity = t['similarity'] if t else 0.0
        score = v_similarity * (1 - text_weight) + t_similarity * text_weight

        combined += {
            'chunk_id':            chunk_id,
            'document_id':         (v or t)['document_id'],
            'content':             (v or t)['content'],
            'similarity':          score,
            'vector_similarity':   v_similarity,
            'text_similarity':     t_similarity,
            'metadata':            (v or t)['metadata'],
            'document_title':      (v or t)['document_title'],
            'document_source':     (v or t)['document_source'],
        },

    combined.sort(key=lambda x: x['similarity'], reverse=True)

    return combined[:limit] if limit > 0 else combined


async def get_document_chunks(document_id: str) -> list[dict]:

    _ck: AsyncClient = await get_ck_async_client()

    query = """
        SELECT id AS chunk_id, content, chunk_index, metadata FROM llm.chunks
        WHERE document_id = %(document_id)s ORDER BY chunk_index ASC
    """

    try:
        result = await _ck.query(query, parameters={'document_id': document_id})
    except Exception as e:
        logger.error(f'Failed to get chunks for document{document_id}: {e}')
        return []
    finally:
        await _ck.close()

    rows = result.named_results()

    return [
        {
            'chunk_id':         row['chunk_id'],
            'content':          row['content'],
            'chunk_index':      row['chunk_index'],
            'metadata':         json.loads(row['metadata']) if row['metadata'] else {},
        } for row in rows
    ]


async def update_chunk_content(chunk_id: str, content: str) -> bool:

    _ck: AsyncClient = await get_ck_async_client()

    query = """
        ALTER TABLE llm.chunks UPDATE content = %(content)s, updated_at = now()
        WHERE id = %(chunk_id)s
    """

    try:
        await _ck.command(query, parameters={'chunk_id': chunk_id, 'content': content})
    except Exception as e:
        logger.error(f'Failed to update chunk {chunk_id}: {e}')
        return False
    finally:
        await _ck.close()

    logger.info(f'Updated chunk {chunk_id}.')

    return True


async def execute_query(query: str, params: dict | None = None) -> Generator[dict, None, None]:

    _ck: AsyncClient = await get_ck_async_client()

    try:
        result = await _ck.query(query, parameters=params)
    except Exception as e:
        logger.error(f'Failed to execute query {query}: {e}')
        return None
    finally:
        await _ck.close()

    return result.named_results()


def create_document_summaries_view(llm_db: str = 'llm') -> bool:

    _ck: Client = get_ck_client()

    view = f'{llm_db}.document_summaries'
    drop_view = f'DROP VIEW IF EXISTS {view}'

    create_view = f"""
        CREATE VIEW {view} AS
        SELECT
            d.id,
            d.title,
            d.source,
            d.created_at,
            d.updated_at,
            d.metadata,
            COUNT(c.id) AS chunk_count,
            AVG(c.token_count) AS avg_tokens_per_chunk,
            SUM(c.token_count) AS total_tokens
        FROM {llm_db}.documents d
        LEFT JOIN {llm_db}.chunks c ON d.id = c.document_id
        GROUP BY d.id, d.title, d.source, d.created_at, d.updated_at, d.metadata
    """

    try:
        _ck.command(drop_view)
        _ck.command(create_view)
    except Exception as e:
        logger.error(f'Failed to create document summaries view: {e}')
        return False
    finally:
        _ck.close()

    return True



from graphiti_core import Graphiti
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.nodes import EpisodeType

from providers import get_llm_model


class GraphitiClient:

    def __init__(
        self,
        neo4j_uri: str | None = None,
        neo4j_user: str | None = None,
        neo4j_password: str | None = None,
    ) -> None:

        self.neo4j_uri = neo4j_uri or os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
        self.neo4j_user = neo4j_user or os.environ.get('NEO4J_USER', 'neo4j')
        self.neo4j_password = neo4j_password or os.environ.get('NEO4J_PASSWORD', '12345678')

        if not self.neo4j_password:
            raise ValueError('NEO4J_PASSWORD is not set')

        self.llm_base_url = os.environ.get('LLM_BASE_URL', 'http://localhost:11434/v1')
        self.llm_api_key = os.environ.get('LLM_API_KEY', 'abc')
        self.llm_choice = os.environ.get('LLM_CHOICE', 'llama3.1')

        logger.info(f'LLM Choice: {self.llm_choice}')

        if not self.llm_api_key:
            raise ValueError('LLM_API_KEY is not set')

        self.embedding_base_url = os.environ.get('EMBEDDING_BASE_URL', 'http://localhost:11434/v1')
        self.embedding_api_key = os.environ.get('EMBEDDING_API_KEY', 'abc')
        self.embedding_model = os.environ.get('EMBEDDING_MODEL', 'mxbai-embed-large')
        self.embedding_dimensions = int(os.environ.get('EMBEDDING_DIMENSIONS', '1024'))

        if not self.embedding_api_key:
            raise ValueError('EMBEDDING_API_KEY is not set')

        self.graphiti: Graphiti | None = None
        self._initialized = False

    
    async def initialize(self):

        if self._initialized: return

        try:
            llm_config: LLMConfig = LLMConfig(
                base_url=self.llm_base_url,
                api_key=self.llm_api_key,
                model=self.llm_choice,
                small_model=self.llm_choice,
            )

            embedder_config: OpenAIEmbedderConfig = OpenAIEmbedderConfig(
                base_url=self.embedding_base_url,
                api_key=self.embedding_api_key,
                embedding_model=self.embedding_model,
                embedding_dim=self.embedding_dimensions,
            )

            embedder: OpenAIEmbedder = OpenAIEmbedder(config=embedder_config)
            llm_client: OpenAIClient = OpenAIClient(config=llm_config)

            self.graphiti = Graphiti(
                self.neo4j_uri,
                self.neo4j_user,
                self.neo4j_password,
                llm_client=llm_client,
                embedder=embedder,
                cross_encoder=OpenAIRerankerClient(
                    config=llm_config
                )
            )

            await self.graphiti.build_indices_and_constraints()

            self._initialized = True
            logger.info(f'Graphiti client initialized successfully with LLM: {self.llm_choice} and embedder: {self.embedding_model}')
        except Exception as e:
            logger.error(f'Failed to initialize Graphiti client: {e}')
            raise e


    async def close(self):

        if self.graphiti:
            await self.graphiti.close()
            self.graphiti = None
            self._initialized = False
            logger.info(f'Graphiti client closed successfully!')


    async def add_episode(
        self,
        episode_id: str,
        content: str,
        source: str,
        timestamp: datetime | None = None,
        metadata: dict | None = None,
    ):

        if not self._initialized: await self.initialize()

        episode_timestamp: datetime = timestamp or datetime.now(timezone.utc)

        await self.graphiti.add_episode(
            name=episode_id, 
            episode_body=content,
            source=EpisodeType.text,
            source_description=source,
            reference_time=episode_timestamp,
        )

        logger.info(f'Added episode {episode_id} at {episode_timestamp.isoformat()} to KG.')


    async def clear_graph(self):

        if not self._initialized: await self.initialize()

        try:
            await clear_data(self.graphiti.driver)
            logger.warning('Cleared all data from KG!')
        except Exception as e:
            logger.error(f'Failed to clear graph using clear_data: {e}')
            if self.graphiti: await self.graphiti.close()

            llm_config: LLMConfig = LLMConfig(
                base_url=self.llm_base_url,
                api_key=self.llm_api_key,
                model=self.llm_choice,
                small_model=self.llm_choice,
            )

            embedder: OpenAIEmbedder = OpenAIEmbedder(
                config=OpenAIEmbedderConfig(
                    base_url=self.embedding_base_url,
                    api_key=self.embedding_api_key,
                    embedding_model=self.embedding_model,
                    embedding_dim=self.embedding_dimensions,
                )
            )

            self.graphiti = Graphiti(
                self.neo4j_uri,
                self.neo4j_user,
                self.neo4j_password,
                llm_client=OpenAIClient(config=llm_config),
                embedder=embedder,
                cross_encoder=OpenAIRerankerClient(
                    config=llm_config
                )
            )

            await self.graphiti.build_indices_and_constraints()
            logger.warning('Reinitialized Graphiti client (fresh indices created).')


    async def search(
        self,
        query: str,
        center_node_distance: int = 2,
        use_hybrid_search: bool = True,
    ) -> list[dict]:

        if not self._initialized: await self.initialize()

        try:
            results = await self.graphiti.search(query)
        except Exception as e:
            logger.error(f'Graph search failed: {e}')
            return []

        return [
            {
                'fact':              result.fact,
                'uuid':              str(result.uuid),
                'valid_at':          str(result.valid_at) if hasattr(result, 'valid_at') and result.valid_at else None,
                'invalid_at':        str(result.invalid_at) if hasattr(result, 'invalid_at') and result.invalid_at else None,
                'source_node_uuid':  str(result.source_node_uuid) if hasattr(result, 'source_node_uuid') and result.source_node_uuid else None,
            } for result in results
        ]


    async def get_related_entities(
        self,
        entity_name: str,
        relationship_types: list[str] | None = None,
        depth: int = 1,
    ) -> dict | None:

        if not self._initialized: await self.initialize()

        try:
            results = await self.graphiti.search(f'relationship involving {entity_name}')
        except Exception as e:
            logger.error(f'Graph search failed: {e}')
            return None

        related_entities, facts = set(), []

        for result in results:
            facts += {
                'fact':              result.fact,
                'uuid':              str(result.uuid),
                'valid_at':          str(result.valid_at) if hasattr(result, 'valid_at') and result.valid_at else None,
            },

            if entity_name.lower() in result.fact.lower():
                related_entities.add(entity_name)

        return {
            'central_entity':         entity_name,
            'related_facts':          facts,
            'search_method':          'graphiti_semantic_search',
        }


    async def get_entity_timeline(
        self,
        entity_name: str,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[dict]:

        if not self._initialized: await self.initialize()

        try:
            results = await self.graphiti.search(f'timeline history of {entity_name}')
        except Exception as e:
            logger.error(f'Graph search failed: {e}')
            return []

        timeline = []
        for result in results:
            timeline += {
                'fact':         result.fact,
                'uuid':         str(result.uuid),
                'valid_at':     str(result.valid_at) if hasattr(result, 'valid_at') and result.valid_at else None,
                'invalid_at':   str(result.invalid_at) if hasattr(result, 'invalid_at') and result.invalid_at else None,
            },

        timeline.sort(key=lambda x: x.get('valid_at') or '', reverse=True)
        return timeline


    async def get_graph_statistics(self) -> dict:

        if not self._initialized: await self.initialize()

        try:
            results = await self.graphiti.search('test')
        except Exception as e:
            return {
                'graphiti_initialized': False,
                'error': str(e),
            }

        return {
            'graphiti_initialized':       True,
            'sample_search_results':      len(results),
            'note':                       'Detailed statistics require direct Neo4j access.',
        }


graph = GraphitiClient()

async def initialize_graph():

    await graph.initialize()


async def close_graph():

    await graph.close()


async def add_to_knowledge_graph(
    content: str,
    source: str,
    episode_id: str | None = None,
    metadata: dict | None = None,
) -> str:

    if not episode_id:
        episode_id = f'episode_{datetime.utcnow().isoformat()}'

    await graph.add_episode(
        episode_id=episode_id,
        content=content,
        source=source,
        metadata=metadata,
    )

    return episode_id


async def search_knowledge_graph(
    query: str,
) -> list[dict]:

    return await graph.search(query)


async def get_entity_relationships(
    entity: str,
    depth: int = 2,
) -> dict | None:

    return await graph.get_related_entities(entity, depth=depth)


async def test_graph_connection(
) -> bool:

    try:
        await graph.initialize()
    except Exception as e:
        logger.error(f'Failed to initialize graph connection: {e}')
        return False

    stats = await graph.get_graph_statistics()
    logger.info(f'Graph connection test successful: {stats}')

    return True