import os, sys
from datetime import datetime, date, timedelta, timezone
import asyncio, json, uuid, hashlib
from dotenv import load_dotenv
from loguru import logger
from dataclasses import dataclass
from openai import RateLimitError, APIError
from collections import OrderedDict
from collections.abc import Callable

from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'
CUR_DIR = SRC_DIR / 'graph_rag'
sys.path += str(CUR_DIR),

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

from providers import get_embedding_client, get_embedding_model
from chunker import DocumentChunk, ChunkingConfig, create_chunker


class EmbeddingGenerator:

    def __init__(
        self,
        model:          str = get_embedding_model(),
        batch_size:     int = 100,
        max_retries:    int = 3,
        retry_delay:    float = 1.0,
    ):

        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self.model_configs = {
            'mxbai-embed-large': {'dimensions': 1024, 'max_tokens':  8191}
        }

        if model in self.model_configs:
            self.config = self.model_configs[model]
        else:
            logger.warning(f'Unknown embedding model: {model}, using default config ...')
            self.config = {'dimensions': 1024, 'max_tokens':  8191}

        self.embedding_client = get_embedding_client()


    async def generate_embedding(
        self,
        text: str,
    ) -> list[float]:

        if len(text) > self.config['max_tokens'] * 4:
            text = text[:self.config['max_tokens'] * 4]

        for attempt in range(self.max_retries):
            try:
                response = await self.embedding_client.embeddings.create(
                    model=self.model,
                    input=text,
                    dimensions=self.config['dimensions'],
                )

            except RateLimitError as e:
                if attempt == self.max_retries - 1:
                    logger.error(f'Rate limit exceeded: {e}')
                    raise

                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f'Rate limit exceeded, retrying in {delay} seconds ...')
                await asyncio.sleep(delay)

            except APIError as e:
                logger.error(f'OpenAI API error: {e}')
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(self.retry_delay)

            except Exception as e:
                logger.error(f'Unexpected error generating embedding: {e}')
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(self.retry_delay)

            return response.data[0].embedding


    async def generate_embeddings_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        processed_texts = []
        for text in texts:
            if not text or not text.strip():
                processed_texts += '',
                continue

            if len(text) > self.config['max_tokens'] * 4:
                text = text[:self.config['max_tokens'] * 4]

            processed_texts += text,

        for attempt in range(self.max_retries):
            try:
                response = await self.embedding_client.embeddings.create(
                    model=self.model,
                    input=processed_texts,
                    dimensions=self.config['dimensions'],
                )

            except RateLimitError as e:
                if attempt == self.max_retries - 1:
                    raise

                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f'Rate limit exceeded, retrying in {delay} seconds ...')
                await asyncio.sleep(delay)

            except APIError as e:
                logger.error(f'OpenAI API error in batch: {e}')
                if attempt == self.max_retries - 1:
                    return await self._process_individually(processed_texts)
                await asyncio.sleep(self.retry_delay)

            except Exception as e:
                logger.error(f'Unexpected error generating embedding in batch: {e}')
                if attempt == self.max_retries - 1:
                    return await self._process_individually(processed_texts)
                await asyncio.sleep(self.retry_delay)

            return [data.embedding for data in response.data]


    async def _process_individually(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        embeddings = []

        for text in texts:
            try:
                if not text or text.strip():
                    embeddings += [0.0] * self.config['dimensions'],
                    continue

                embedding = await self.generate_embedding(text)
                embeddings += embedding,

                await asyncio.sleep(0.1)

            except Exception as e:
                logger.error(f'Failed to embed text: {e}')
                embeddings += [0.0] * self.config['dimensions'],

        return embeddings


    async def embed_chunks(
        self,
        chunks: list[DocumentChunk],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[DocumentChunk]:

        if not chunks: return []

        logger.info(f'Generating embedding for {len(chunks)} chunks ...')

        embedded_chunks = []
        total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[i:i + self.batch_size]
            batch_texts = [chunk.content for chunk in batch_chunks]

            try:
                embeddings = await self.generate_embeddings_batch(batch_texts)

            except Exception as e:
                logger.error(f'Failed to process batch {i//self.batch + 1}: {e}')

                for chunk in batch_chunks:
                    chunk.metadata.update({
                        'embedding_error':          str(e),
                        'embedding_generated_at':   datetime.utcnow().isoformat(),
                    })
                    chunk.embedding = [0.0] * self.config['dimensions']
                    embedded_chunks += chunk,

            for chunk, embedding in zip(batch_chunks, embeddings):
                embedded_chunk = DocumentChunk(
                    content=chunk.content,
                    index=chunk.index,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    metadata={
                        **chunk.metadata,
                        'embedding_model':          self.model,
                        'embedding_generated_at':   datetime.utcnow().isoformat(),
                    },
                    token_count=chunk.token_count,
                )

                embedded_chunk.embedding = embedding
                embedded_chunks += embedded_chunk,

            if progress_callback:
                progress_callback(i//self.batch_size + 1, total_batches)


        logger.info(f'Generated embedding for {len(embedded_chunks)} chunks.')
        return embedded_chunks


    async def embed_query(self, query: str) -> list[float]:

        return await self.generate_embedding(query)


    def get_embedding_dimension(self) -> int:

        return self.config['dimensions']


class EmbeddingCache:

    def __init__(self, max_size: int = 1000):
        self.max_size:      int = max_size
        self._store:        OrderedDict[str, list[float]] = OrderedDict()

    def get(self, text: str) -> list[float] | None:
        key= self._hash_text(text)
        if key in self._store:
            self._store.move_to_end(key, last=True)
            return self._store[key]

        return None

    def put(self, text: str, embedding: list[float]) -> None:
        key = self._hash_text(text)

        if key in self._store:
            self._store[key] = embedding
            self._store.move_to_end(key, last=True)
            return

        self._store[key] = embedding
        self._store.move_to_end(key, last=True)

        if len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def _hash_text(self, text: str) -> str:
        return hashlib.md5(text.encode('utf-8')).hexdigest()


def create_embedder(
    model:     str = get_embedding_model(),
    use_cache: bool = True,
    **kwargs,
) -> EmbeddingGenerator:

    embedder = EmbeddingGenerator(
        model=model,
        **kwargs,
    )

    if use_cache:
        cache = EmbeddingCache()
        original_generate = embedder.generate_embedding

        async def cached_generate(text: str) -> list[float]:
            cached = cache.get(text)
            if cached is not None:
                return cached

            embeding = await original_generate(text)
            cache.put(text, embeding)
            return embeding

        embedder.generate_embedding = cached_generate

    return embedder

async def main():

    config = ChunkingConfig(
        chunk_size=200,
        use_semantic_splitting=False,
    )
    chunker = create_chunker(config)
    embedder = create_embedder()

    sample_text = """
        Google's AI initiatives include advanced language models, computer vision,
        and machine learning research. The company has invested heavily in
        transformer architectures and neural network optimization.
        
        Microsoft's partnership with OpenAI has led to integration of GPT models
        into various products and services, making AI accessible to enterprise
        customers through Azure cloud services.
    """

    chunks = chunker.chunk_document(
        content=sample_text,
        title='Big Tech AI Initiatives',
        source='example.md',
    )

    logger.info(f'Created {len(chunks)} chunks.')

    def progress_callback(current: int, total: int):
        logger.info(f'Processing batch {current}/{total} ...')

    embedded_chunks = await embedder.embed_chunks(chunks, progress_callback)

    for i, chunk in enumerate(embedded_chunks):
        logger.info(f'Chunk {i}: {len(chunk.content)} chars, embedding dim: {len(chunk.embedding)}')

    query_embedding = await embedder.embed_query('Google AI research')
    logger.info(f'Query embedding: {len(query_embedding)} dims')


if __name__ == '__main__':
    asyncio.run(main())