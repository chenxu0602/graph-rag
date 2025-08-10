import os, sys
from datetime import datetime, date, timedelta, timezone
import asyncio, json, uuid, re
from dotenv import load_dotenv
from loguru import logger
from dataclasses import dataclass
from pydantic_ai import Agent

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


from providers import get_llm_model, get_ingestion_model


@dataclass
class ChunkingConfig:
    chunk_size:                 int = 500
    chunk_overlap:              int = 50
    max_chunk_size:             int = 1000
    min_chunk_size:             int = 100
    use_semantic_splitting:     bool = True
    preserve_structure:         bool = True

    def __post_init__(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(f'chunk_overlap {self.chunk_overlap} must be less than chunk_size {self.chunk_size}')

        if self.min_chunk_size <= 0:
            raise ValueError(f'min_chunk_size {self.min_chunk_size} must be greater than 0')


@dataclass
class DocumentChunk:
    content:        str
    index:          int
    start_char:     int
    end_char:       int
    metadata:       dict
    token_count:    int | None = None

    def __post_init__(self):
        if self.token_count is None:
            self.token_count = len(self.content) // 4


class SemanticChunker:

    def __init__(
        self,
        config: ChunkingConfig,
    ):
        self.config = config
        self.client = get_ingestion_model()
        self.model  = get_ingestion_model()


    async def chunk_document(
        self,
        content:      str,
        title:        str,
        source:       str,
        metadata:     dict | None = None,
    ) -> list[DocumentChunk]:

        if not content.strip(): return []

        base_metadata = {
            'title':          title,
            'source':         source,
            'chunk_method':   'semantic',
            **(metadata or {}) ,
        }

        if self.config.use_semantic_splitting and len(content) > self.config.chunk_size:
            try:
                semantic_chunks = await self._semantic_chunk(content)
            except Exception as e:
                logger.warning(f'Semantic chunking failed, falling back to simple chunking: {e}')

            if semantic_chunks:
                return self._create_chunk_objects(
                    semantic_chunks,
                    content,
                    base_metadata,
                )

        return self._simple_chunk(content, base_metadata)


    def _simple_chunk(
        self,
        content:       str,
        base_metadata: dict,
    ) -> list[DocumentChunk]:

        chunks = self._simple_split(content)
        return self._create_chunk_objects(
            chunks,
            content,
            base_metadata 
        )


    def _simple_split(self, text: str) -> list[str]:

        chunks, start = [], 0

        while start < len(text):
            end = start + self.config.chunk_size

            if end >= len(text):
                chunks += text[start:],
                break

            chunk_end = end
            for i in range(end, max(start + self.config.min_chunk_size, end - 100), -1):
                if text[i] in '.!?\n':
                    chunk_end = i + 1
                    break

            chunks += text[start:chunk_end],
            start = chunk_end - self.config.chunk_overlap

        return chunks


    def _create_chunk_objects(
        self,
        chunks:             list[str],
        original_content:   str,
        base_metadata:      dict,
    ) -> list[DocumentChunk]:

        chunk_objects, curr_pos = [], 0

        for i, chunk in enumerate(chunks):
            start_pos: int = original_content.find(chunk, curr_pos)

            if start_pos == -1: start_pos = curr_pos

            end_pos = start_pos + len(chunk)

            chunk_metadata = {
                **base_metadata,
                'chunk_method': 'semantic' if self.config.use_semantic_splitting else 'simple',
                'total_chunks': len(chunks),
            }

            chunk_objects += DocumentChunk(
                content=chunk.strip(),
                index=i,
                start_char=start_pos,
                end_char=end_pos,
                metadata=chunk_metadata,
            ),

            curr_pos = end_pos

        return chunk_objects


    async def _semantic_chunk(
        self,
        content: str,
    ) -> list[str]:

        sections: list[str] = self._split_on_structure(content)

        chunks, curr_chunk = [], ''

        for section in sections:
            potential_chunk = curr_chunk + '\n\n' + section if curr_chunk else section

            if len(potential_chunk) > self.config.chunk_size:
                if curr_chunk:
                    chunks += curr_chunk.strip(),
                    curr_chunk = ''

                if len(section) > self.config.max_chunk_size:
                    sub_chunks = await self._split_long_section(section)
                    chunks.extend(sub_chunks)
                else:
                    curr_chunk = section
            else:
                curr_chunk = potential_chunk

        if curr_chunk: chunks += curr_chunk.strip()

        return [chunk for chunk in chunks  if len(chunk.strip()) >= self.config.min_chunk_size]


    def _split_on_structure(
        self,
        content: str,
    ) -> list[str]:

        patterns = [
            r'\n#{1,6}\s+.+?\n',                   # Markdown headers
            r'\n\n+',                              # Multiple newlines (paragraph breaks)
            r'\n[-*+]\s+',                         # List items
            r'\n\d\.\s+',                          # Numbered list items
            r'\n```.*?```\n',                      # Code blocks
            r'\n\|\s*.+?\|\s*\n',                  # Tables
        ]

        sections = [content]

        for pattern in patterns:
            new_sections = []
            for section in sections:
                parts = re.split(f'({pattern})', section, flags=re.MULTILINE | re.DOTALL)
                new_sections.extend(part for part in parts if part.strip())

            sections = new_sections

        return sections


    async def _split_long_section(
        self,
        section: str,
    ) -> list[str]:

        prompt = f"""
            Split the following text into semantically coherent chunks. Each chunk should:
            1. Be roughly {self.config.chunk_size} characters long
            2. End at natural semantic boundaries
            3. Maintain context and readability
            4. Not exceed {self.config.max_chunk_size} characters
            
            Return only the split text with "---CHUNK---" as separator between chunks.
            
            Text to split:
            {section}
        """

        try:
            temp_agent = Agent(self.model)
            response = await temp_agent.run(prompt)
        except Exception as e:
            logger.error(f'LLM chunking failed: {e}')
            return self._simple_split(section)

        result = response.data
        chunks = [chunk.strip() for chunk in result.split('---CHUNK---') if chunk.strip()]

        valid_chunks = []
        for chunk in chunks:
            if self.config.min_chunk_size <= len(chunk) <= self.config.max_chunk_size:
                valid_chunks += chunk,

        return valid_chunks if valid_chunks else self._simple_split(section)



class SimpleChunker:

    def __init__(
        self, 
        config: ChunkingConfig,
    ):
        self.config = config

    def chunk_document(
        self,
        content:  str,
        title:    str,
        source:   str,
        metadata: dict | None = None,
    ) -> list[DocumentChunk]:

        if not content.strip(): return []

        base_metadata = {
            'title':          title,
            'source':         source,
            'chunk_method':   'simple',
            **(metadata or {}) ,
        }

        paragraphs = re.split(r'\n\s*\n', content)
        chunks = []

        curr_chunk, curr_pos, chunk_index = '', 0, 0

        for paragraph in paragraphs:

            paragraph = paragraph.strip()
            if not paragraph: continue

            potential_chunk = curr_chunk + '\n\n' + paragraph if curr_chunk else paragraph

            if len(potential_chunk) > self.config.chunk_size:
                if curr_chunk:
                    chunks += self._create_chunk(
                        curr_chunk,
                        chunk_index,
                        curr_pos,
                        curr_pos + len(curr_chunk),
                        base_metadata.copy(),
                    ),

                    overlap_start = max(0, len(curr_chunk) - self.config.chunk_overlap)
                    curr_pos += overlap_start
                    chunk_index += 1

                curr_chunk = paragraph
            else:
                curr_chunk = potential_chunk

    
        if curr_chunk:
            chunks += self._create_chunk(
                curr_chunk,
                chunk_index,
                curr_pos,
                curr_pos + len(curr_chunk),
                base_metadata.copy(),
            ),

        for chunk in chunks:
            chunk.metadata['total_chunks'] = len(chunks)

        return chunks


    def _create_chunk(
        self,
        content:        str,
        index:          int,
        start_pos:      int,
        end_pos:        int,
        metadata:       dict,
    ) -> DocumentChunk:

        return DocumentChunk(
            content=content.strip(),
            index=index,
            start_char=start_pos,
            end_char=end_pos,
            metadata=metadata,
        )
    

def create_chunker(
    config: ChunkingConfig,
) -> SimpleChunker | SemanticChunker:

    if config.use_semantic_splitting: return SemanticChunker(config)
    else: return SimpleChunker(config)


async def main():

    config = ChunkingConfig(
        chunk_size=500,
        chunk_overlap=50,
        use_semantic_splitting=True,
    )

    chunker = create_chunker(config)

    sample_text = """
        # Big Tech AI Initiatives
    
        ## Google's AI Strategy
        Google has been investing heavily in artificial intelligence research and development.
        Their main focus areas include:
        
        - Large language models (LaMDA, PaLM, Gemini)
        - Computer vision and image recognition
        - Natural language processing
        - AI-powered search improvements
        
        The company's DeepMind division continues to push the boundaries of AI research,
        with breakthrough achievements in protein folding prediction and game playing.
        
        ## Microsoft's Partnership with OpenAI
        Microsoft's strategic partnership with OpenAI has positioned them as a leader
        in the generative AI space. Key developments include:
        
        1. Integration of GPT models into Office 365
        2. Azure OpenAI Service for enterprise customers
        3. Investment in OpenAI's continued research
    """

    chunks = await chunker.chunk_document(
        content=sample_text,
        title='Sample Title',
        source='Sample Source',
    )

    for i, chunk in enumerate(chunks):
        print(f'Chunk {i}: {len(chunk.content)} chars')
        print(f'Content: {chunk.content[:100]} ...')
        print(f'Metadata: {chunk.metadata}\n')
        print('---')


    
if __name__ == '__main__':
    asyncio.run(main())


