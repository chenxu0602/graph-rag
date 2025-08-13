import os, sys
from datetime import datetime, date, timedelta, timezone
import asyncio, json, uuid
from dotenv import load_dotenv
from loguru import logger
from collections import defaultdict
from functools import lru_cache
import re

from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / 'src'
CONFIG_DIR = SRC_DIR / 'config'
CUR_DIR = SRC_DIR / 'graph_rag'

sys.path.insert(0, str(CUR_DIR))

from databases import GraphitiClient
from chunker import DocumentChunk, ChunkingConfig, create_chunker

from typing import TypedDict, Any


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


import spacy
from spacy.pipeline import EntityRuler
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans
from spacy.tokens import Span

try:
    from rapidfuzz import process
    HAVE_FUZZ = True
except Exception:
    HAVE_FUZZ = False



@lru_cache(None)
def entities(
    entity_file: Path = CONFIG_DIR / 'entities.json',
) -> dict:
    with open(entity_file, 'r') as f:
        data = json.load(f)
    return data


class Entities(TypedDict):
    companies:      list[dict[str, Any]]
    people:         list[dict[str, Any]]
    locations:      list[dict[str, Any]]
    technologies:   list[dict[str, Any]]
    commodities:    list[dict[str, Any]]
    blockchains:    list[dict[str, Any]]
    crypto_assets:  list[dict[str, Any]]
    protocols:      list[dict[str, Any]]
    identifiers:    list[dict[str, Any]]


class EntityExtractor:

    def __init__(
        self,
        model: str = 'en_core_web_md',
    ):

        self.entities = entities()

        try:
            self.nlp = spacy.load(model, disable=['tagger', 'parser', 'lemmatizer'])
        except Exception as e:
            logger.error(f'Failed to load spacy model {model}: {e}')
            raise e

        # EntityRuler to guarantee your company lexicon shows up as ORG
        self.ruler: EntityRuler = self.nlp.add_pipe('entity_ruler', before='ner')

        companies = sorted(self.entities['companies'], key=len, reverse=True)
        self.ruler.add_patterns(
            [
                {
                    'label':   'ORG',
                    'pattern': name,
                }
                for name in companies
            ]
        )

        # Phrase matchers (boundary-safe, case-insensitive)
        self.tech_matcher = PhraseMatcher(self.nlp.vocab, attr='LOWER')
        self.tech_matcher.add('TECH', [self.nlp.make_doc(t) for t in self.entities['technologies']])

        self.cmdty_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.cmdty_matcher.add("CMDTY", [self.nlp.make_doc(t) for t in self.entities['commodities']])

        self.company_alias   = {k.casefold(): v for k, v in self.entities['company_alias'].items()}
        self.commodity_alias = {k.casefold(): v for k, v in self.entities['commodity_alias'].items()}

        self._suffix_re = re.compile(r"\b(inc|inc\.|incorporated|corp|corp\.|co|co\.|ltd|ltd\.|llc|plc|gmbh|ag|se|s\.a\.|s\.p\.a\.|bv|a/s|kk)\b", re.I)
        self._punct_re = re.compile(r"[’'`\"()\.]")


        # New for cryto
        self.chain_matcher   = PhraseMatcher(self.nlp.vocab, attr='LOWER')
        self.asset_matcher   = PhraseMatcher(self.nlp.vocab, attr='LOWER')
        self.protocol_matcher= PhraseMatcher(self.nlp.vocab, attr='LOWER')

        self.chain_matcher.add('CHAIN',      [self.nlp.make_doc(t) for t in self.entities.get('blockchains', [])])
        self.asset_matcher.add('ASSET',      [self.nlp.make_doc(t) for t in self.entities.get('crypto_assets', [])])
        self.protocol_matcher.add('PROTOCOL',[self.nlp.make_doc(t) for t in self.entities.get('protocols', [])])

        self.blockchain_alias = {k.casefold(): v for k, v in self.entities.get('blockchain_alias',{}).items()}
        self.asset_alias      = {k.casefold(): v for k, v in self.entities.get('asset_alias',{}).items()}
        self.protocol_alias   = {k.casefold(): v for k, v in self.entities.get('protocol_alias',{}).items()}

        # Identifier regexes (precompiled)
        self._evm_addr  = re.compile(r"\b0x[a-fA-F0-9]{40}\b")
        self._evm_tx    = re.compile(r"\b0x[a-fA-F0-9]{64}\b")
        self._ens       = re.compile(r"\b[a-z0-9-]{3,}\.eth\b", re.I)
        self._sol_addr  = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{32,44}\b")  # base58
        self._btc_bech  = re.compile(r"\bbc1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{14,74}\b")
        self._btc_legacy= re.compile(r"\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b")


    def extract_many(
        self,
        texts: list[str],
    ) -> list[Entities]:

        out = []
        for doc in self.nlp.pipe(texts, batch_size=16):
            out += self._extract_from_doc(doc),

        return out


    def extract_one(self, text: str) -> Entities:

        return self._extract_from_doc(self.nlp(text))


    def _extract_from_doc(self, doc) -> Entities:
        # Boundary-safe phrase matches
        tech_spans   = [Span(doc, start, end, label=self.nlp.vocab.strings['TECH']) for _, start, end  in self.tech_matcher(doc)]
        cmdty_spans  = [Span(doc, start, end, label=self.nlp.vocab.strings['CMDTY']) for _, start, end in self.cmdty_matcher(doc)]
        chain_spans  = [Span(doc, start, end, label=self.nlp.vocab.strings['CHAIN']) for _, start, end in self.chain_matcher(doc)]
        asset_spans  = [Span(doc, start, end, label=self.nlp.vocab.strings['ASSET']) for _, start, end in self.asset_matcher(doc)]
        proto_spans  = [Span(doc, start, end, label=self.nlp.vocab.strings['PROTOCOL']) for _, start, end in self.protocol_matcher(doc)]


        spans = filter_spans(
                                list(doc.ents) \
                              + tech_spans \
                              + cmdty_spans \
                              + chain_spans \
                              + asset_spans \
                              + proto_spans
                            )

        companies, people, locations, technologies, commodities = [], [], [], [], []
        blockchains, crypto_assets, protocols, identifiers = [], [], [], []

        for span in spans:
            if span.label_ == 'ORG':
                companies += self._company_record(span),
            elif span.label_ == 'PERSON':
                people += self._span_record(span),
            elif span.label_ in ('GPE', 'LOC'):
                locations += self._span_record(span),
            elif span.label_ == 'TECH':
                technologies +=  self._canon_record(span, self._canon_tech),
            elif span.label_ == 'CMDTY':
                commodities += self._canon_record(span, self._canon_cmdty),
            elif span.label_ == 'CHAIN':
                blockchains += self._canon_record(span, self._canon_chain),
            elif span.label_ == 'ASSET':
                crypto_assets += self._canon_record(span, self._canon_asset),
            elif span.label_ == 'PROTOCOL':
                protocols += self._canon_record(span, self._canon_protocol),

        # de-dup (keep first occurrence for stable offsets)
        companies       = self._uniq(companies,    key=lambda x: x['canonical'].casefold())
        people          = self._uniq(people,       key=lambda x: x['text'].casefold())
        locations       = self._uniq(locations,    key=lambda x: x['text'].casefold())
        technologies    = self._uniq(technologies, key=lambda x: x['canonical'].casefold())
        commodities     = self._uniq(commodities,  key=lambda x: x['canonical'].casefold())

        # identifiers via regex (keep offsets)
        identifiers.extend(self._scan_identifiers(doc.text))
        blockchains   = self._uniq(blockchains,   key=lambda x: x['canonical'].casefold())
        crypto_assets = self._uniq(crypto_assets, key=lambda x: x['canonical'].casefold())
        protocols     = self._uniq(protocols,     key=lambda x: x['canonical'].casefold())
        identifiers   = self._uniq(identifiers,   key=lambda x: (x['type'], x['text']))

        entity = Entities(
            companies       = companies,
            people          = people,
            locations       = locations,
            technologies    = technologies,
            commodities     = commodities,
            blockchains     = blockchains,
            crypto_assets   = crypto_assets,
            protocols       = protocols,
            identifiers     = identifiers,
        )

        return entity


    @staticmethod
    def _span_record(span) -> dict[str, Any]:

        return {
            'text':         span.text,
            'start':        span.start_char,
            'end':          span.end_char,
        }


    def _company_record(self, span) -> dict[str, Any]:

        raw = span.text
        canon = self._canon_company(raw)
        rec = self._span_record(span)
        rec['canonical'] = canon
        return rec


    def _canon_record(self, span, canon_fn) -> dict[str, Any]:

        rec = self._span_record(span)
        rec['canonical'] = canon_fn(span.text)
        return rec


    def _canon_company(self, name: str) -> str:

        s = self._punct_re.sub('', name).strip()
        s = self._suffix_re.sub('', s).strip()
        s = re.sub(r'\s{2,}', ' ', s)
        key = s.casefold()

        if key in self.company_alias:
            return self.company_alias[key]

        if HAVE_FUZZ:
            match = process.extractOne(
                key,
                list(self.company_alias.keys()),
                score_cutoff=92,
            )

            if match:
                return self.company_alias[match[0]]

        return s


    def _canon_cmdty(self, name: str) -> str:

        key = name.casefold().strip()
        if key in self.commodity_alias:
            return self.commodity_alias[key]

        if HAVE_FUZZ:
            match = process.extractOne(
                key,
                list(self.commodity_alias.keys()),
                score_cutoff=92,
            )

            if match:
                return self.commodity_alias[match[0]]
        # Title-case single words; keep multiwords as-is
        return name if ' ' in name else name.title()


    def _canon_tech(self, term: str) -> str:
        # Gentle canonicalization for tech terms
        t = term.strip()
        # Normalize common variants
        if t.lower() in {"ai", "artificial intelligence"}:
            return "Artificial Intelligence"
        if t.lower() in {"ml", "machine learning"}:
            return "Machine Learning"
        if t.lower() in {"llm", "large language model", "large-language model"}:
            return "Large Language Model"
        if t.lower() in {"nlp", "natural language processing"}:
            return "Natural Language Processing"

        return t


    def _canon_chain(self, name: str) -> str:
        key = name.casefold().strip()
        return self.blockchain_alias.get(key, name)

    def _canon_asset(self, name: str) -> str:
        key = name.casefold().strip()
        return self.asset_alias.get(key, name if ' ' in name else name.upper())

    def _canon_protocol(self, name: str) -> str:
        key = name.casefold().strip()
        return self.protocol_alias.get(key, name)


    def _scan_identifiers(self, text: str) -> list[dict[str, Any]]:
        out = []
        def rec(_type, m):
            out.append({"type": _type, "text": m.group(0), "start": m.start(), "end": m.end()})
        for m in self._evm_addr.finditer(text):   rec("evm_address", m)
        for m in self._evm_tx.finditer(text):     rec("evm_tx", m)
        for m in self._ens.finditer(text):        rec("ens", m)
        for m in self._sol_addr.finditer(text):   rec("sol_address", m)
        for m in self._btc_bech.finditer(text):   rec("btc_address_bech32", m)
        for m in self._btc_legacy.finditer(text): rec("btc_address_legacy", m)
        return out


    @staticmethod
    def _uniq(
        items: list[dict[str, Any]],
        key,
    ) -> list[dict[str, Any]]:

        seen, out = set(), []
        for it in items:
            k = key(it)
            if k not in seen:
                seen.add(k)
                out += it,
        return out



class GraphBuilder:

    def __init__(self):
        self.graph_client = GraphitiClient()
        self._initialized = False
        self.extractor = EntityExtractor()


    async def initialize(self):
        if not self._initialized:
            await self.graph_client.initialize()
            self._initialized = True
            logger.info('Graph client initialized')


    async def close(self):
        if self._initialized:
            await self.graph_client.close()
            self._initialized = False
            logger.info('Graph client closed')


    async def add_document_to_graph(
        self,
        ref_time:           datetime,
        chunks:             list[DocumentChunk],
        document_title:     str,
        document_source:    str,
        document_metadata:  dict | None = None,
        batch_size:         int = 3,
        size_cap:           int = 6000,
    ) -> dict:

        if not self._initialized: await self.initialize()
        if not chunks: return {'episodes_created': 0, 'errors': []}

        logger.info(f"Adding {len(chunks)} chunks to knowledge graph for document: {document_title}")
        logger.info("⚠️ Large chunks will be truncated to avoid Graphiti token limits.")

        oversized_chunks = [i for i, chunk in enumerate(chunks) if len(chunk.content) > size_cap]
        if oversized_chunks:
            logger.warning(f"Found {len(oversized_chunks)} chunks over {size_cap} chars that will be truncated: {oversized_chunks}")

        episodes_created, errors = 0, []

        for i, chunk in enumerate(chunks):
            episode_id = f'{document_source}_{chunk.index}_{datetime.now(timezone.utc).timestamp()}'
            source_desc = f'Document: {document_title} (Chunk: {chunk.index})'

            logger.info(f'Processing chunk {i} {episode_id} ...')

            try:
                episode_content = self._prepare_episode_content(
                    chunk,
                    document_title,
                    document_metadata,
                )

                await self.graph_client.add_episode(
                    episode_id=episode_id,
                    content=episode_content,
                    source=source_desc,
                    timestamp=ref_time,
                    metadata={
                        'document_title':       document_title,
                        'document_source':      document_source,
                        'chunk_index':          chunk.index,
                        'original_length':      len(chunk.content),
                        'processed_length':     len(episode_content),
                    },
                )
            except Exception as e:
                error_msg = f'Failed to add chunk {chunk.index} to graph: {str(e)}'
                logger.error(error_msg)
                errors += error_msg,
                continue

            episodes_created += 1
            logger.info(f"✓ Added episode {episode_id} to knowledge graph ({episodes_created}/{len(chunks)})")

            if i < len(chunks) - 1: await asyncio.sleep(0.2)

        result = {
            'episodes_created':     episodes_created,
            'total_chunks':         len(chunks),
            'errors':               errors,
        } 

        return result


    def _prepare_episode_content(
        self,
        chunk: DocumentChunk,
        document_title: str,
        document_metadata: dict | None = None,
        size_cap: int = 6000,
    ) -> str:

        content = chunk.content

        if len(content) > size_cap:
            truncated_content = content[:size_cap]
            last_sentence_end = max(
                truncated_content.rfind('.'),
                truncated_content.rfind('!'),
                truncated_content.rfind('?'),
            )

            if last_sentence_end > size_cap * 0.7:
                content = truncated_content[:last_sentence_end + 1] + ' [TRUNCATED]'
            else:
                content = truncated_content + ' [TRUNCATED]'

            logger.warning(f'Truncated chunk {chunk.index} from {len(chunk.content)} to {len(content)} chars for Graphiti.')

        if document_title and len(content) < size_cap - 100:
            episode_content = f'[Doc: {document_title[:50]}]\n\n{content}'
        else:
            episode_content = content

        return episode_content


    def _estimate_tokens(self, text: str) -> int:
        return len(text) // 4


    def _is_content_too_large(
        self,
        content:     str,
        max_tokens:  int = 7000,
    ) -> bool:
        return self._estimate_tokens(content) > max_tokens


    async def extract_entities_from_chunks(
        self,
        chunks:          list[DocumentChunk],
    ) -> list[DocumentChunk]:

        logger.info(f'Extracting entities from {len(chunks)} chunks ...')

        texts = [c.content for c in chunks]
        results = self.extractor.extract_many(texts)

        enriched_chunks = []

        for chunk, ents in zip(chunks, results):
            enriched_chunk = DocumentChunk(
                content=chunk.content,
                index=chunk.index,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                metadata={
                    **chunk.metadata,
                    'entities':               ents,
                    'entity_extraction_date': datetime.now(timezone.utc).isoformat(),
                },
                token_count=chunk.token_count,
            )

            if hasattr(chunk, 'embedding'):
                enriched_chunk.embedding = chunk.embedding

            enriched_chunks += enriched_chunk,

        logger.info(f'Entity extraction complete. {len(enriched_chunks)} chunks enriched with entities.')
        return enriched_chunks


    def _extract_entity_group(
        self,
        content:    str,
        group:      str,
    ) -> list[str]:

        return []


    async def clear_graph(self):
        if not self._initialized: await self.initialize()
        logger.warning('Clearing knowledge graph ...')
        await self.graph_client.clear_graph()
        logger.info('Knowledge graph cleared.')



def create_graph_builder() -> GraphBuilder:
    return GraphBuilder()


async def main():

    # Create chunker and graph builder
    config = ChunkingConfig(chunk_size=300, use_semantic_splitting=True)
    chunker = create_chunker(config)
    graph_builder = create_graph_builder()
    
    sample_text = """
        Ukraine’s experience is not unique. Across the Global South, recurring “dollar doom loop” dynamics, Fed rate hikes, collapsing local currencies, and capital controls are driving households and businesses to seek USD exposure by any means available. Stablecoins have emerged as the go-to instrument, offering digital, dollar-denominated liquidity.
        This bottom-up demand, layered over restrictive capital controls, has created persistent price gaps between official FX rates and peer-to-peer (P2P) stablecoin markets. Out of these dislocations, a parallel FX system is taking shape, one that functions outside traditional rails, reflects real market pricing, and moves billions in capital through stablecoin rails each year.
        This report focuses on how those price gaps give rise to arbitrage opportunities within P2P marketplaces on CEXs, particularly in countries with capital controls, black market FX rates, and volatile macro conditions. Whether you're a capital allocator, a fintech operator, or a researcher, understanding this system is critical. What began as a workaround to broken banking rails has matured into a shadow FX network across the Global South.
    """
    
    # Chunk the document
    chunks = await chunker.chunk_document(
        content=sample_text,
        title="AI Company Developments",
        source="example.md"
    )
    
    print(f"Created {len(chunks)} chunks")
    
    # Extract entities
    enriched_chunks = await graph_builder.extract_entities_from_chunks(chunks)
    
    for i, chunk in enumerate(enriched_chunks):
        print(f"Chunk {i}: {chunk.metadata.get('entities', {})}")
    
    # Add to knowledge graph
    try:
        result = await graph_builder.add_document_to_graph(
            ref_time=datetime.now(timezone.utc),
            chunks=enriched_chunks,
            document_title="Blockchain dev",
            document_source="example.md",
            document_metadata={"topic": "Crypto", "date": "2024"}
        )
        
        print(f"Graph building result: {result}")
        
    except Exception as e:
        print(f"Graph building failed: {e}")
    
    finally:
        await graph_builder.close()


if __name__ == "__main__":
    asyncio.run(main())