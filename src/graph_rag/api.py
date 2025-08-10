from numpy._core.numeric import full
from aiohttp.hdrs import AGE
import os, sys
from datetime import datetime, date, timedelta, timezone
import asyncio, json, uuid
from dotenv import load_dotenv
from loguru import logger
from contextlib import asynccontextmanager
from functools import lru_cache
import argparse, importlib
from typing import AsyncGenerator, Generator

from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'
CUR_DIR = SRC_DIR / 'graph_rag'
sys.path += str(CUR_DIR),

from agents import rag_agent, AgentDependencies

from databases import (
    create_session,
    get_session,
    add_message,
    get_session_messages,
    test_clickhouse_connection,
    initialize_graph,
    close_graph,
    test_graph_connection,
    graph,
)

from models import (
    ChatRequest,
    ChatResponse,
    SearchRequest,
    SearchResponse,
    StreamDelta,
    ErrorResponse,
    HealthStatus,
    ToolCall
)

from tools import (
    vector_search_tool,
    hybrid_search_tool,
    graph_search_tool,
    list_documents_tool,
    VectorSearchInput,
    GraphSearchInput,
    HybridSearchInput,
    DocumentListInput,
)


load_dotenv(ROOT_DIR / '.env')

APP_ENV = os.environ.get('APP_ENV', 'dev')
APP_HOST = os.environ.get('APP_HOST', '0.0.0.0')
APP_PORT = os.environ.get('APP_PORT', 8000)
APP_VERSION = os.environ.get('APP_VERSION', '0.1.0')
LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')

logger.remove()

logger.add(
    sink=sys.stdout,
    format='<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | '
           '<level>{level}</level> | '
           '<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | '
           '<level>{message}</level>',
    level='INFO' if APP_ENV == 'dev' else LOG_LEVEL.upper()
)


from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
import uvicorn


@asynccontextmanager
async def lifespan(app: FastAPI) ->  AsyncGenerator[None, None]:

    logger.info('Starting up agentic RAG API ...')

    try:
        await initialize_graph()
        logger.info('Graph database initialized successfully.')

        db_ok = await test_clickhouse_connection()
        graph_ok = await test_graph_connection()

        if not db_ok:
            logger.error('ClickHouse connection failed!')
            raise Exception('ClickHouse connection failed!')

        if not graph_ok:
            logger.error('Graph connection failed!')
            raise Exception('Graph connection failed!')

        logger.info(f'Agentic RAG API startup completed.')
    except Exception as e:
        logger.error(f'Startup failed: {e}')
        raise e

    yield

    logger.info(f'Shutting down agentic RAG API ...')

    try:
        await close_graph()
        logger.info('Graph database closed successfully.')
    except Exception as e:
        logger.error(f'Failed to close graph database: {e}')

    logger.info(f'Agentic RAG API shutdown completed.')
    

app: FastAPI = FastAPI(
    title='Agentic RAG with Knowleldge Graph',
    description='AI agent combining vector search and knowledge graph for cryptocurrencies',
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)


async def get_or_create_session(request: ChatRequest) -> str:

    if request.session_id:
        session = await get_session(request.session_id)
        if session:
            return request.session_id

    return await create_session(
        user_id=request.user_id,
        metadata=request.metadata or {},
    )


async def get_conversation_context(
    session_id: str,
    max_messages: int = 20,
) -> list[dict]:

    messages = await get_session_messages(session_id, limit=max_messages)

    return [
        {
            'role':         msg['role'],
            'content':      msg['content'],
        }
        for msg in messages
    ]


def extract_tool_calls(result) -> list[ToolCall]:

    tools_used = []

    try:
        messages = result.all_messages()

        for message in messages:
            if hasattr(message, 'parts'):
                for part in message.parts:
                    if part.__class__.__name__ == 'ToolCallPart':
                        try:
                            logger.debug(f'ToolCallPart attributes: {dir(part)}')
                            logger.debug(f'ToolCallPart content: tool_name={getattr(part, "tool_name", None)}')

                            tool_name = str(part.tool_name) if hasattr(part, 'tool_name') else 'Unknown'

                            tool_args = {}
                            if hasattr(part, 'args') and part.args is not None:
                                try:
                                    tool_args = json.loads(part.args)
                                    logger.debug(f'Parsed args  from JSON string: {tool_args}')
                                except json.JSONDecodeError as e:
                                    logger.debug(f'Failed to parse args: {e}')
                                    tool_args = {}
                            elif isinstance(part.args, dict):
                                tool_args = part.args
                                logger.debug(f'Args already a dict: {tool_args}')

                            if hasattr(part, 'args_as_dict'):
                                try:
                                    tool_args = part.args_as_dict()
                                    logger.debug(f'Got args from args_as_dict: {tool_args}')
                                except:
                                    pass

                            tool_call_id = None
                            if hasattr(part, 'tool_call_id'):
                                tool_call_id = str(part.tool_call_id) if part.tool_call_id else None

                            tool_call_data = {
                                'tool_name': tool_name,
                                'args': tool_args,
                                'tool_call_id': tool_call_id,
                            }

                            logger.debug(f'Creating ToolCall with data: {tool_call_data}')
                            tools_used += ToolCall(**tool_call_data),
                        except Exception as e:
                            logger.debug(f'Failed to parse tool call part: {e}')
                            continue

    except Exception as e:
        logger.warning(f'Failed to extract tool calls: {e}')

    return tools_used


async def save_conversation_turn(
    session_id: str,
    user_message: str,
    assistant_message: str,
    metadata: dict | None = None,
):

    await add_message(
        session_id=session_id,
        role='user',
        content=user_message,
        metadata=metadata or {},
    )

    await add_message(
        session_id=session_id,
        role='assistant',
        content=assistant_message,
        metadata=metadata or {},
    )


async def execute_agent(
    message: str,
    session_id: str,
    user_id: str | None = None,
    save_conversation: bool = True,
) -> tuple[str, list[ToolCall]]:

    try:
        deps = AgentDependencies(
            session_id=session_id,
            user_id=user_id,
        )

        context = await get_conversation_context(session_id)
        full_prompt = message
        if context:
            context_str = '\n'.join(
                f'{msg["role"]}: {msg["content"]}'
                for msg in context[-6:]
            )

            full_prompt = f'Previous conversation:\n{context_str}\n\nCurrent question: {message}'

        result = await rag_agent.run(full_prompt, deps=deps)
        response = result.data
        tool_used = extract_tool_calls(result)

    except Exception as e:
        logger.error(f'Agent execution failed: {e}')
        error_response = f'I encountered an error while processing your request: {str(e)}'

        if save_conversation:
            await save_conversation_turn(
                session_id=session_id,
                user_message=message,
                assistant_message=error_response,
                metadata={'error': str(e)},
            )

        return error_response, []

    if save_conversation:
        await save_conversation_turn(
            session_id=session_id,
            user_message=message,
            assistant_message=response,
            metadata={
                'user_id': user_id,
                'tool_calls': len(tool_used),
            }
        )

    return response, tool_used


@app.get('/health', response_model=HealthStatus)
async def health_check():
    """Health check endpoint."""
    try:
        db_status = await test_clickhouse_connection()
        graph_status = await test_graph_connection()

        if db_status and graph_status:
            status = 'healthy'
        elif db_status or graph_status:
            status = 'degraded'
        else:
            status = 'unhealthy'
    except Exception as e:
        logger.error(f'Health check failed: {e}')
        raise HTTPException(status_code=500, detail='Health check failed')

    return HealthStatus(
        status=status,
        database=db_status,
        graph_database=graph_status,
        llm_connection=True,
        version=APP_VERSION,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post('/chat', response_model=ChatResponse)
async def chat(request: ChatRequest) :

    try:
        session_id = await get_or_create_session(request)

        response, tool_used = await execute_agent(
            message=request.message,
            session_id=session_id,
            user_id=request.user_id, 
        )
    except Exception as e:
        logger.error(f'Chat endpoint failed: {e}')
        return HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        message=response,
        session_id=session_id,
        tool_used=tool_used,
        metadata={'search_type': str(request.search_type)}
    )


@app.post('/chat/stream')
async def chat_stream(request: ChatRequest):

    try:
        session_id = await get_or_create_session(request)

        async def generate_stream():

            try:
                yield f'data: {json.dumps({"type": "session", "session_id": session_id})}\n\n'

                deps = AgentDependencies(
                    session_id=session_id,
                    user_id=request.user_id,
                )

                context = await get_conversation_context(session_id)

                full_prompt = request.message
                if context:
                    context_str = '\n'.join(
                        f'{msg["role"]}: {msg["content"]}'
                        for msg in context[-6:]
                    )

                    full_prompt = f'Previous conversation:\n{context_str}\n\nCurrent question: {request.message}'

                await add_message(
                    session_id=session_id,
                    role='user',
                    content=request.message,
                    metadata={'user_id': request.user_id},
                )

                full_response = ''

                async with rag_agent.iter(full_prompt, deps=deps) as run:
                    async for node in run:
                        if rag_agent.is_model_request_node(node):
                            async with node.stream(run.ctx) as request_stream:
                                async for event in request_stream:
                                    from pydantic_ai.messages import PartStartEvent, PartDeltaEvent, TextPartDelta

                                    if isinstance(event, PartStartEvent) and event.part.part_kind == 'text':
                                        delta_content = event.part.content
                                        yield f'data: {json.dumps({"type": "text", "content": delta_content})}\n\n'
                                        full_response += delta_content
                                    elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                                        delta_content = event.delta.content_delta
                                        yield f'data: {json.dumps({"type": "text", "content": delta_content})}\n\n'
                                        full_response += delta_content
                                    else:
                                        logger.debug(f'Unknown event: {event}')
                                        
                result = run.result
                tools_used = extract_tool_calls(result)

                if tools_used:
                    tools_data = [
                        {
                            'tool_name':             tool.tool_name,
                            'args':                  tool.args,
                            'tooll_call_id':         tool.tool_call_id,
                        }
                        for tool in tools_used
                    ]
                    yield f'data: {json.dumps({"type": "tools", "tools": tools_data})}\n\n'

                await add_message(
                    session_id=session_id,
                    role='assistant',
                    content=full_response,
                    metadata={
                        'streamed':       True,
                        'tool_calls':     len(tools_used), 
                    }
                )

                yield f'data: {json.dumps({"type": "end"})}\n\n'
            except Exception as e:
                logger.error(f'Stream error: {e}')
                error_chunk = {
                    'type':          'error',
                    'content':       f'Stream error: {str(e)}', 
                }
                yield f'data: {json.dumps(error_chunk)}\n\n'

        return StreamingResponse(
            generate_stream(),
            media_type='text/plain',
            headers={
                'Cache-Control': 'no-cache',
                'Connection':    'keep-alive',
                'Content-type':  'text/event-stream',
            }
        )
    
    except Exception as e:
        logger.error(f'Streaming chat failed: {e}')
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/search/vector')
async def search_vector(request: SearchRequest):

    try:
        input_data = VectorSearchInput(
            query=request.query,
            limit=request.limit,
            dim=request.dim,
        )

        start_time = datetime.utcnow()
        results = await vector_search_tool(input_data)
        end_time   = datetime.utcnow()
    except Exception as e:
        logger.error(f'Vector search failed: {e}')
        raise HTTPException(status_code=500, detail=str(e))

    query_time = (end_time - start_time).total_seconds() * 1000

    return SearchResponse(
        results=results,
        total_results=len(results),
        search_type='vector',
        query_time_ms=query_time,
    )


@app.post('/search/graph')
async def search_graph(
    request: SearchRequest,
):

    try:
        input_data = GraphSearchInput(
            query=request.query,
        )

        start_time = datetime.utcnow()
        results = await graph_search_tool(input_data)
        end_time   = datetime.utcnow()
    except Exception as e:
        logger.error(f'Graph search failed: {e}')
        raise HTTPException(status_code=500, detail=str(e))

    query_time = (end_time - start_time).total_seconds() * 1000

    return SearchResponse(
        results=results,
        total_results=len(results),
        search_type='graph',
        query_time_ms=query_time,
    )


@app.post('/search/hybrid')
async def search_hybrid(request: SearchRequest):

    try:
        input_data = HybridSearchInput(
            query=request.query,
            limit=request.limit,
            dim=request.dim,
        )

        start_time = datetime.utcnow()
        results = await hybrid_search_tool(input_data)
        end_time   = datetime.utcnow()
    except Exception as e:
        logger.error(f'Hybrid search failed: {e}')
        raise HTTPException(status_code=500, detail=str(e))

    query_time = (end_time - start_time).total_seconds() * 1000

    return SearchResponse(
        results=results,
        total_results=len(results),
        search_type='hybrid',
        query_time_ms=query_time,
    )


@app.post('/documents')
async def list_documents_endpoint(
    limit: int = 20,
    offset: int = 0,
):

    try:
        input_data = DocumentListInput(limit=limit, offset=offset)
        documents = await list_documents_tool(input_data)
    except Exception as e:
        logger.error(f'List documents failed: {e}')
        raise HTTPException(status_code=500, detail=str(e))

    return {
        'documents':     documents,
        'total':         len(documents),
        'limit':         limit,
        'offset':        offset,
    }


@app.get('/sessions/{session_id}')
async def get_session_info(session_id: str):

    try:
        session = await get_session(session_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f'Session retrieval failed: {e}')
        raise HTTPException(status_code=500, detail=str(e))

    if not session:
        raise HTTPException(status_code=404, detail='Session not found')

    return session


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception,
):

    logger.error(f'Unhandled exception: {exc}')

    return ErrorResponse(
        error=str(exc),
        error_type=type(exc).__name__,
        request_id=str(uuid.uuid4()),
    )


@app.get('/')
def read_root():

    return {'message': 'Agentic RAG API is running.'}


if __name__ == '__main__':

    uvicorn.run(
        'graph_rag.api:app',
        host=APP_HOST,
        port=int(APP_PORT),
        reload=APP_ENV == 'dev',
        log_level=LOG_LEVEL.lower(),
    )