import os, sys
from typing import AsyncGenerator, Generator
from datetime import datetime, date, timedelta, timezone
import asyncio, json, uuid
from dotenv import load_dotenv
from loguru import logger
import re, argparse, glob, yaml
from collections.abc import Callable

from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'
CUR_DIR = SRC_DIR / 'graph_rag'
sys.path.insert(0, str(CUR_DIR))

from chunker import DocumentChunk, ChunkingConfig, create_chunker
from embedder import create_embedder
from graph_builder import create_graph_builder

from databases import get_ck_async_client, AsyncClient
from databases import initialize_graph, close_graph
from databases import generate_uuid_from_message
from models import IngestionConfig, IngestionResult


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


class DocumentIngestionPipeline:

    def __init__(
        self,
        config:                 IngestionConfig,
        documents_folder_str:   str,
        clean_before_ingestion: bool = False,
    ):

        self.config = config
        self.documents_folder = ROOT_DIR / documents_folder_str
        self.clean_before_ingestion = clean_before_ingestion

        self.chunker_config = ChunkingConfig(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            max_chunk_size=config.max_chunk_size,
            use_semantic_splitting=config.use_semantic_chunking,
        )

        self.chunker = create_chunker(self.chunker_config)
        self.embedder = create_embedder()
        self.graph_builder = create_graph_builder()

        self._initialized = False


    async def initialize(self):

        if self._initialized: return

        logger.info(f'Initializing document ingestion pipeline ...')

        await initialize_graph()
        await self.graph_builder.initialize()

        self._initialized = True
        logger.info(f'Ingestion pipeline initialized.')


    async def close(self):

        if self._initialized:
            await self.graph_builder.close()
            await close_graph()
            self._initialized = False


    async def ingest_documents(
        self,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[IngestionResult]:

        if not self._initialized: await self.initialize()

        if self.clean_before_ingestion: await self._clean_clickhouse()

        markdown_files = self._find_markdown_files()

        if not markdown_files:
            logger.warning(f'No markdown files found in {self.documents_folder}')
            return []

        logger.info(f'Found {len(markdown_files)} markdown files in {self.documents_folder}')

        results = []

        for i, file_path in enumerate(markdown_files):
            try:
                logger.info(f'Processing file {i + 1}/{len(markdown_files)}: {file_path}')
                result = await self._ingest_single_document(file_path)
            except Exception as e:
                logger.error(f'Failed to process {file_path}: {e}')
                result = IngestionResult(
                    document_id='',
                    title=file_path.stem,
                    chunks_created=0,
                    entities_extracted=0,
                    relationships_created=0,
                    processing_time_ms=0,
                    errors=[str(e)],
                )

            results += result,
            if progress_callback: progress_callback(i + 1, len(markdown_files))

        total_chunks = sum(result.chunks_created for result in results)
        total_errors = sum(len(result.errors) for result in results)

        logger.info(f'Ingestion complete: {len(results)} documents, {total_chunks} chunks, {total_errors} errors')
        return results


    async def _ingest_single_document(
        self,
        file_path: Path,
    ) -> IngestionResult:

        start_time = datetime.now(timezone.utc)

        document_content = self._read_document(file_path)
        date_str, document_title = file_path.stem.split('_', 1)
        document_source = str(file_path.parent)

        document_metadata = self._extract_document_metadata(document_content, file_path)

        logger.info(f'Processing document: {document_title} from ***{document_source}***')

        chunks = await self.chunker.chunk_document(
            content=document_content,
            title=document_title,
            source=document_source,
            metadata=document_metadata, 
        )

        if not chunks:
            logger.warning(f'No chunks created for {document_title}!')
            return IngestionResult(
                document_id='',
                title=document_title,
                chunks_created=0,
                entities_extracted=0,
                relationships_created=0,
                process_time_ms=(datetime.now(timezone.utc) - start_time).total_seconds() * 1000,
                errors=['No chunks created!']
            )

        logger.info(f'Created {len(chunks)} chunks!')

        entities_extracted = 0
        if self.config.extract_entities:
            chunks = await self.graph_builder.extract_entities_from_chunks(chunks)
            entities_extracted = sum(
                len(chunk.metadata.get('entities', {}).get('company', [])) +
                len(chunk.metadata.get('entities', {}).get('technology', [])) +
                len(chunk.metadata.get('entities', {}).get('people', [])) +
                len(chunk.metadata.get('entities', {}).get('commodity', [])) +
                len(chunk.metadata.get('entities', {}).get('location', [])) +
                len(chunk.metadata.get('entities', {}).get('blockchain', [])) +
                len(chunk.metadata.get('entities', {}).get('crypto_asset', [])) +
                len(chunk.metadata.get('entities', {}).get('protocol', [])) 
                for chunk in chunks
            )
            logger.info(f'Extracted {entities_extracted} entities.')

        embedded_chunks = await self.embedder.embed_chunks(chunks)
        logger.info(f'Generated embeddings for {len(embedded_chunks)} chunks.')

        document_id = await self._save_to_clickhouse(
            date_str,
            document_title,
            document_source,
            document_content,
            embedded_chunks,
            document_metadata,
        )
        logger.info(f'Saved document {document_title} with ID {document_id} to ClickHouse.')

        relationships_created, graph_errors = 0, []

        if not self.config.skip_graph_building:
            try:
                logger.info(f'Bulding Knowledge Graph relationships (this may take several minutes) ...')
                graph_result = await self.graph_builder.add_document_to_graph(
                    ref_time=datetime.strptime(date_str, '%Y-%m-%d'),
                    chunks=embedded_chunks,
                    document_title=document_title,
                    document_source=document_source,
                    document_metadata=document_metadata,
                )
                relationships_created = graph_result.get('episodes_created', 0)
                graph_errors = graph_result.get('errors', [])
            except Exception as e:
                error_msg = f'Failed to add to knowledge graph: {str(e)}'
                logger.error(error_msg)
                graph_errors += error_msg,

        processing_time = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000

        return IngestionResult(
            document_id=document_id,
            title=document_title,
            chunks_created=len(embedded_chunks),
            entities_extracted=entities_extracted,
            relationships_created=relationships_created,
            processing_time_ms=processing_time,
            errors=graph_errors,
        )


    def _find_markdown_files(self) -> list[Path]:

        if not self.documents_folder.exists():
            logger.warning(f'Documents folder {self.documents_folder} does not exist!')
            return []

        patterns = ['*.md', '*.markdown', '*.txt']
        files = []

        for pattern in patterns:
            files.extend(p for p in self.documents_folder.glob(pattern))

        return sorted(files)


    def _read_document(self, file_path: Path) -> str:

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()


    def _extract_title(self, content: str, file_path: str) -> str:
        lines = content.split('\n')
        for line in lines[:10]:  # Check first 10 lines
            line = line.strip()
            if line.startswith('# '):
                return line[2:].strip()


    def _extract_document_metadata(
        self,
        content:    str,
        file_path:  Path,
    ) -> dict:

        metadata = {
            'file_path':        str(file_path),
            'file_size':        len(content),
            'ingestion_date':   datetime.now(timezone.utc).isoformat(),
        }

        if content.startswith('---'):
            try:
                end_marker = content.find('\n---\n', 4)
                if end_marker == -1:
                    formatter = content[4:end_marker]
                    yaml_metadata = yaml.safe_load(formatter)
                    if isinstance(yaml_metadata, dict):
                        metadata.update(yaml_metadata)
            except ImportError:
                logger.warning(f'YAML metadata extraction requires PyYAML to be installed!')
            except Exception as e:
                logger.warning(f'Failed to extract YAML metadata: {e}')

        lines = content.split('\n')
        metadata['line_count'] = len(lines)
        metadata['word_count'] = len(content.split())


    async def _save_to_clickhouse(
        self,
        date_str:   str,
        title:      str,
        source:     str,
        content:    str,
        chunks:     list[DocumentChunk],
        metadata:   dict | None = None,
    ) -> str:

        _ck: AsyncClient = await get_ck_async_client()
        
        document_id = generate_uuid_from_message(f'{date_str}_{title}')

        await _ck.insert(
            table='llm.documents',
            data=[(document_id, title, source, content, json.dumps(metadata or {}))],
            column_names=['id', 'title', 'source', 'content', 'metadata'],
        )

        for chunk in chunks:
            embedding_data = None
            if hasattr(chunk, 'embedding') and chunk.embedding is not None:
                embedding_data = chunk.embedding

            chunk_id = generate_uuid_from_message(f'{date_str}_{title}:{chunk.content}') 

            await _ck.insert(
                table='llm.chunks',
                data=[(chunk_id, document_id, chunk.content, embedding_data, chunk.index, json.dumps(chunk.metadata or {}), chunk.token_count)],
                column_names=['id', 'document_id', 'content', 'embedding', 'chunk_index', 'metadata', 'token_count'],
            )

        await _ck.close()

        return document_id


    async def _clean_clickhouse(self):

        logger.warning('Cleaning Clickhouse tables ...')

        _ck: AsyncClient = await get_ck_async_client()

        for table in ['documents', 'chunks', 'sessions', 'messages']:
            try:
                await _ck.command(f'TRUNCATE TABLE llm.{table}')
            except Exception as e:
                logger.error(f'Failed to truncate table {table}: {e}')
                continue

        await _ck.close()
        logger.info(f'Cleaned Clickhouse tables successfully.')

        await self.graph_builder.clear_graph()
        logger.info(f'Knowledge graph cleared.')


async def main():

    parser = argparse.ArgumentParser(description='Ingest documents into vector DB and Knowledge Graph')
    parser.add_argument('--clean', '-c', action='store_true', help='Clean existing data before ingestion.')
    parser.add_argument('--chunk-size', type=int, default=500, help='Chunk size for splitting documents.')
    parser.add_argument('--chunk-overlap', type=int, default=50, help='Chunk overlap size')
    parser.add_argument('--no-semantic', action='store_true', help='Disable semantic chunking.')
    parser.add_argument('--no-entities', action='store_true', help='Disable entity extraction.')
    parser.add_argument('--fast', '-f', action='store_true', help='Fast mode: skip knowledge graph building.')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose mode.')
    parser.add_argument('--document-folder', '-d', type=str, default='data', help='Document folder path.')

    args = parser.parse_args()

    config = IngestionConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        use_semantic_chunking=not args.no_semantic,
        extract_entities=not args.no_entities,
        skip_graph_building=args.fast,
    )

    pipeline = DocumentIngestionPipeline(
        config=config,
        documents_folder_str=args.document_folder,
        clean_before_ingestion=args.clean,
    )

    def progress_callback(current: int, total: int):
        print(f"Progress: {current}/{total} documents processed")
    
    try:
        start_time = datetime.now(timezone.utc)
        results = await pipeline.ingest_documents(progress_callback=progress_callback)
        end_time = datetime.now(timezone.utc)
        total_time = (end_time - start_time).total_seconds()
        
        # Print summary
        print('\n' + '='*50)
        print('INGESTION SUMMARY')
        print('='*50)
        print(f'Documents processed: {len(results)}')
        print(f'Total chunks created: {sum(r.chunks_created for r in results)}')
        print(f'Total entities extracted: {sum(r.entities_extracted for r in results)}')
        print(f'Total graph episodes: {sum(r.relationships_created for r in results)}')
        print(f'Total errors: {sum(len(r.errors) for r in results)}')
        print(f'Total processing time: {total_time:.2f} seconds')
        print()
        
        # Print individual results
        for result in results:
            status = '✓' if not result.errors else '✗'
            print(f'{status} {result.title}: {result.chunks_created} chunks, {result.entities_extracted} entities')
            
            if result.errors:
                for error in result.errors:
                    print(f'  Error: {error}')
        
    except KeyboardInterrupt:
        print('\nIngestion interrupted by user')
    except Exception as e:
        logger.error(f'Ingestion failed: {e}')
        raise
    finally:
        await pipeline.close()


if __name__ == '__main__':
    asyncio.run(main())