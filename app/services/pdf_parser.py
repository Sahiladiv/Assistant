"""
PDF Parsing Service
───────────────────
Uses PyMuPDF to:
1. Detect document structure (sections/headers)
2. Extract text with page-level and section-level metadata
3. Perform sliding-window chunking with overlap
4. Extract images for vision model processing
"""

import re
import os
import uuid
import logging
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import tiktoken

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Known research paper section headers & aliases ──

KNOWN_SECTIONS: dict[str, list[str]] = {
    "Abstract": ["abstract", "summary"],
    "Introduction": ["introduction", "background", "overview", "motivation"],
    "Related Work": [
        "related work", "related works", "literature review",
        "prior work", "previous work", "background and related work",
        "state of the art",
    ],
    "Methodology": [
        "methodology", "method", "methods", "approach", "proposed method",
        "proposed approach", "our approach", "our method", "framework",
        "model", "system design", "architecture", "design",
        "materials and methods",
    ],
    "Experiments": [
        "experiments", "experiment", "experimental setup",
        "experimental results", "experimental evaluation",
        "evaluation", "empirical evaluation", "results and analysis",
        "setup", "experimental settings",
    ],
    "Results": [
        "results", "findings", "main results", "quantitative results",
        "qualitative results",
    ],
    "Discussion": [
        "discussion", "analysis", "discussion and analysis",
        "discussion and limitations", "limitations",
    ],
    "Conclusion": [
        "conclusion", "conclusions", "concluding remarks",
        "summary and conclusion", "conclusion and future work",
        "future work", "conclusions and future work",
    ],
    "Acknowledgments": [
        "acknowledgments", "acknowledgements", "acknowledgment",
    ],
    "References": [
        "references", "bibliography", "works cited", "citations",
    ],
    "Appendix": [
        "appendix", "appendices", "supplementary material",
        "supplementary", "supplemental material",
    ],
}

# Flattened alias → canonical name lookup
_ALIAS_MAP: dict[str, str] = {}
for canonical, aliases in KNOWN_SECTIONS.items():
    for alias in aliases:
        _ALIAS_MAP[alias] = canonical


def _normalize_header(text: str) -> str | None:
    """Try to match raw text to a known section header."""
    cleaned = re.sub(r"^\d+[\.\)]\s*", "", text.strip())  # strip leading numbers
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    lower = cleaned.lower()
    if lower in _ALIAS_MAP:
        return _ALIAS_MAP[lower]
    # Partial match: if the cleaned text starts with a known alias
    for alias, canonical in _ALIAS_MAP.items():
        if lower.startswith(alias):
            return canonical
    return None


# ── Data classes ──

@dataclass
class Section:
    header: str
    canonical_header: str | None
    level: int
    page_number: int


@dataclass
class TextBlock:
    text: str
    page_number: int
    section_header: str | None = None
    is_header: bool = False
    font_size: float = 0.0


@dataclass
class TextChunk:
    content: str
    page_number: int
    page_number_end: int | None
    section_header: str | None
    chunk_index: int
    token_count: int


@dataclass
class ExtractedImage:
    image_bytes: bytes
    page_number: int
    image_index: int
    section_header: str | None
    caption: str | None
    bbox: tuple[float, float, float, float]
    ext: str  # png, jpeg, etc.


@dataclass
class ParseResult:
    title: str | None
    authors: str | None
    abstract: str | None
    total_pages: int
    sections: list[Section]
    chunks: list[TextChunk]
    images: list[ExtractedImage]


# ── Tokenizer ──

_tokenizer = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


# ── PDF Parser ──

class PDFParser:
    def __init__(self, file_path: str, image_output_dir: str | None = None):
        self.file_path = file_path
        self.image_output_dir = image_output_dir or os.path.join(
            settings.UPLOAD_DIR, "images"
        )
        os.makedirs(self.image_output_dir, exist_ok=True)
        self.doc: fitz.Document | None = None

    def parse(self) -> ParseResult:
        """Full pipeline: open → structure → chunk → images."""
        self.doc = fitz.open(self.file_path)
        total_pages = len(self.doc)

        # Step 1: Extract all text blocks with font metadata
        blocks = self._extract_text_blocks()

        # Step 2: Detect structure (headers / sections)
        sections = self._detect_sections(blocks)

        # Step 3: Assign section headers to blocks
        self._assign_sections_to_blocks(blocks, sections)

        # Step 4: Extract title, authors, abstract
        title = self._extract_title(blocks)
        authors = self._extract_authors(blocks)
        abstract = self._extract_abstract(blocks)

        # Step 5: Sliding window chunking with overlap
        chunks = self._chunk_blocks(blocks)

        # Step 6: Extract images
        images = self._extract_images(sections)

        self.doc.close()
        return ParseResult(
            title=title,
            authors=authors,
            abstract=abstract,
            total_pages=total_pages,
            sections=sections,
            chunks=chunks,
            images=images,
        )

    # ──────────────────────────────────────────────
    # Step 1: Extract text blocks
    # ──────────────────────────────────────────────

    def _extract_text_blocks(self) -> list[TextBlock]:
        """Extract text blocks with font size info from every page."""
        blocks: list[TextBlock] = []
        for page_num, page in enumerate(self.doc, start=1):
            page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:  # text blocks only
                    continue
                for line in block.get("lines", []):
                    line_text = ""
                    max_font_size = 0.0
                    for span in line.get("spans", []):
                        line_text += span.get("text", "")
                        max_font_size = max(max_font_size, span.get("size", 0))
                    line_text = line_text.strip()
                    if line_text:
                        blocks.append(TextBlock(
                            text=line_text,
                            page_number=page_num,
                            font_size=max_font_size,
                        ))
        return blocks

    # ──────────────────────────────────────────────
    # Step 2: Detect sections / headers
    # ──────────────────────────────────────────────

    def _detect_sections(self, blocks: list[TextBlock]) -> list[Section]:
        """Identify section headers using font size heuristics + known header matching."""
        if not blocks:
            return []

        # Compute median font size as baseline body text size
        sizes = [b.font_size for b in blocks if b.font_size > 0]
        if not sizes:
            return []
        sizes.sort()
        median_size = sizes[len(sizes) // 2]

        sections: list[Section] = []
        for block in blocks:
            text = block.text.strip()
            if not text or len(text) > 150:  # headers are short
                continue

            is_larger = block.font_size > median_size * 1.15
            is_bold_looking = text.isupper() or text == text.title()
            has_numbering = bool(re.match(r"^\d+[\.\)]\s+", text))
            canonical = _normalize_header(text)

            # Heuristic: consider it a header if it matches known sections
            # OR if it's significantly larger font + short text
            if canonical or (is_larger and len(text) < 80):
                level = 1
                if block.font_size > median_size * 1.4:
                    level = 1
                elif block.font_size > median_size * 1.15:
                    level = 2 if not canonical else 1
                elif canonical:
                    level = 1
                else:
                    level = 2

                header_text = canonical or re.sub(r"^\d+[\.\)]\s*", "", text).strip()
                block.is_header = True
                sections.append(Section(
                    header=header_text,
                    canonical_header=canonical,
                    level=level,
                    page_number=block.page_number,
                ))

        return sections

    # ──────────────────────────────────────────────
    # Step 3: Assign sections to blocks
    # ──────────────────────────────────────────────

    def _assign_sections_to_blocks(
        self, blocks: list[TextBlock], sections: list[Section]
    ):
        """Tag every block with its current section header."""
        section_idx = 0
        current_header: str | None = None

        for block in blocks:
            # Advance section pointer if we've reached or passed the next section
            while (
                section_idx < len(sections)
                and (
                    block.page_number > sections[section_idx].page_number
                    or (
                        block.page_number == sections[section_idx].page_number
                        and block.is_header
                        and block.text.strip().lower().startswith(
                            sections[section_idx].header.lower()[:10]
                        )
                    )
                )
            ):
                current_header = sections[section_idx].header
                section_idx += 1

            block.section_header = current_header

    # ──────────────────────────────────────────────
    # Step 4: Extract metadata
    # ──────────────────────────────────────────────

    def _extract_title(self, blocks: list[TextBlock]) -> str | None:
        """Title is typically the largest text on the first page."""
        first_page = [b for b in blocks if b.page_number == 1 and not b.is_header]
        if not first_page:
            return None
        largest = max(first_page[:15], key=lambda b: b.font_size)
        if largest.font_size > 0:
            return largest.text.strip()
        return None

    def _extract_authors(self, blocks: list[TextBlock]) -> str | None:
        """Authors are often the second-largest text on page 1, below the title."""
        first_page = [b for b in blocks if b.page_number == 1]
        if len(first_page) < 2:
            return None
        # Heuristic: look at blocks right after the title (indices 1-5)
        for block in first_page[1:6]:
            text = block.text.strip()
            # Authors often contain commas, "and", or institutional affiliations
            if ("," in text or " and " in text.lower()) and len(text) < 500:
                return text
        return None

    def _extract_abstract(self, blocks: list[TextBlock]) -> str | None:
        """Look for blocks tagged under the Abstract section."""
        abstract_blocks = [
            b for b in blocks
            if b.section_header and b.section_header.lower() == "abstract"
            and not b.is_header
        ]
        if abstract_blocks:
            return " ".join(b.text for b in abstract_blocks).strip()
        # Fallback: search for "Abstract" keyword in early blocks
        for i, block in enumerate(blocks[:30]):
            if block.text.strip().lower().startswith("abstract"):
                parts = [block.text]
                for b in blocks[i + 1 : i + 10]:
                    if b.is_header:
                        break
                    parts.append(b.text)
                return " ".join(parts).strip()
        return None

    # ──────────────────────────────────────────────
    # Step 5: Sliding window chunking with overlap
    # ──────────────────────────────────────────────

    def _chunk_blocks(self, blocks: list[TextBlock]) -> list[TextChunk]:
        """
        Metadata-aware sliding window chunking:
        - Respects section boundaries (never merges across sections unless necessary)
        - Target chunk size: CHUNK_SIZE tokens
        - Overlap: CHUNK_OVERLAP_PERCENT of chunk size
        - Each chunk tagged with page number(s) and section header
        """
        target_tokens = settings.CHUNK_SIZE
        overlap_tokens = int(target_tokens * settings.CHUNK_OVERLAP_PERCENT / 100)
        min_tokens = settings.MIN_CHUNK_SIZE

        # Filter out header-only blocks for chunking
        content_blocks = [b for b in blocks if not b.is_header and b.text.strip()]

        if not content_blocks:
            return []

        # Group blocks by section
        section_groups: list[list[TextBlock]] = []
        current_section: str | None = "___INIT___"
        current_group: list[TextBlock] = []

        for block in content_blocks:
            if block.section_header != current_section:
                if current_group:
                    section_groups.append(current_group)
                current_group = [block]
                current_section = block.section_header
            else:
                current_group.append(block)
        if current_group:
            section_groups.append(current_group)

        chunks: list[TextChunk] = []
        chunk_index = 0

        for group in section_groups:
            group_chunks = self._sliding_window_chunk(
                group, target_tokens, overlap_tokens, min_tokens, chunk_index
            )
            chunks.extend(group_chunks)
            chunk_index += len(group_chunks)

        return chunks

    def _sliding_window_chunk(
        self,
        blocks: list[TextBlock],
        target_tokens: int,
        overlap_tokens: int,
        min_tokens: int,
        start_index: int,
    ) -> list[TextChunk]:
        """Sliding window over blocks within a single section."""
        # Concatenate all text with page tracking
        segments: list[tuple[str, int, str | None]] = []  # (text, page, section)
        for b in blocks:
            segments.append((b.text, b.page_number, b.section_header))

        # Tokenize all text to work at the token level
        full_text = " ".join(s[0] for s in segments)
        tokens = _tokenizer.encode(full_text)

        if len(tokens) <= target_tokens:
            # Entire section fits in one chunk
            pages = sorted(set(s[1] for s in segments))
            return [TextChunk(
                content=full_text.strip(),
                page_number=pages[0],
                page_number_end=pages[-1] if len(pages) > 1 else None,
                section_header=segments[0][2],
                chunk_index=start_index,
                token_count=len(tokens),
            )]

        # Build a character→page mapping for accurate page tracking
        char_to_page: list[int] = []
        for text, page, _ in segments:
            char_to_page.extend([page] * len(text))
            char_to_page.append(page)  # for the joining space

        chunks: list[TextChunk] = []
        pos = 0
        idx = start_index

        while pos < len(tokens):
            end = min(pos + target_tokens, len(tokens))
            chunk_tokens = tokens[pos:end]
            chunk_text = _tokenizer.decode(chunk_tokens).strip()

            if len(chunk_tokens) < min_tokens and chunks:
                # Too small — merge with previous chunk
                prev = chunks[-1]
                merged_text = prev.content + " " + chunk_text
                merged_tokens = count_tokens(merged_text)
                # Find page range of this leftover
                char_start = len(_tokenizer.decode(tokens[:pos]))
                char_end = min(char_start + len(chunk_text), len(char_to_page) - 1)
                leftover_pages = set(
                    char_to_page[i]
                    for i in range(
                        min(char_start, len(char_to_page) - 1),
                        min(char_end + 1, len(char_to_page)),
                    )
                )
                all_pages = {prev.page_number}
                if prev.page_number_end:
                    all_pages.add(prev.page_number_end)
                all_pages |= leftover_pages
                sorted_pages = sorted(all_pages)

                chunks[-1] = TextChunk(
                    content=merged_text,
                    page_number=sorted_pages[0],
                    page_number_end=sorted_pages[-1] if len(sorted_pages) > 1 else None,
                    section_header=prev.section_header,
                    chunk_index=prev.chunk_index,
                    token_count=merged_tokens,
                )
                break

            # Determine page range for this chunk
            char_start = len(_tokenizer.decode(tokens[:pos]))
            char_end = min(char_start + len(chunk_text), len(char_to_page) - 1)
            page_set = set(
                char_to_page[i]
                for i in range(
                    min(char_start, len(char_to_page) - 1),
                    min(char_end + 1, len(char_to_page)),
                )
            )
            sorted_pages = sorted(page_set) if page_set else [segments[0][1]]

            chunks.append(TextChunk(
                content=chunk_text,
                page_number=sorted_pages[0],
                page_number_end=sorted_pages[-1] if len(sorted_pages) > 1 else None,
                section_header=segments[0][2],
                chunk_index=idx,
                token_count=len(chunk_tokens),
            ))
            idx += 1

            # Advance with overlap
            advance = max(target_tokens - overlap_tokens, 1)
            pos += advance

        return chunks

    # ──────────────────────────────────────────────
    # Step 6: Extract images
    # ──────────────────────────────────────────────

    def _extract_images(self, sections: list[Section]) -> list[ExtractedImage]:
        """Extract meaningful images from the PDF (skip tiny icons/logos)."""
        images: list[ExtractedImage] = []
        MIN_WIDTH = 100
        MIN_HEIGHT = 100

        # Build page→section mapping
        page_to_section: dict[int, str] = {}
        for sec in reversed(sections):  # reversed so first section per page wins
            page_to_section[sec.page_number] = sec.header

        for page_num, page in enumerate(self.doc, start=1):
            image_list = page.get_images(full=True)
            img_idx = 0

            for img_info in image_list:
                xref = img_info[0]
                try:
                    pix = fitz.Pixmap(self.doc, xref)
                except Exception:
                    continue

                if pix.width < MIN_WIDTH or pix.height < MIN_HEIGHT:
                    pix = None
                    continue

                # Convert CMYK to RGB
                if pix.n > 4:
                    pix = fitz.Pixmap(fitz.csRGB, pix)

                ext = "png"
                image_bytes = pix.tobytes(ext)

                # Save to disk
                img_filename = f"{uuid.uuid4().hex}.{ext}"
                img_path = os.path.join(self.image_output_dir, img_filename)
                with open(img_path, "wb") as f:
                    f.write(image_bytes)

                # Try to find a caption near the image
                caption = self._find_caption(page, page_num)

                # Determine section
                section_header = page_to_section.get(page_num)

                images.append(ExtractedImage(
                    image_bytes=image_bytes,
                    page_number=page_num,
                    image_index=img_idx,
                    section_header=section_header,
                    caption=caption,
                    bbox=(0, 0, pix.width, pix.height),
                    ext=ext,
                ))
                img_idx += 1
                pix = None

        return images

    def _find_caption(self, page: fitz.Page, page_num: int) -> str | None:
        """Try to find figure/table captions on the page."""
        text = page.get_text("text")
        # Look for "Figure N:" or "Fig. N:" or "Table N:" patterns
        patterns = [
            r"((?:Figure|Fig\.?)\s+\d+[.:]\s*.+?)(?:\n|$)",
            r"(Table\s+\d+[.:]\s*.+?)(?:\n|$)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()[:500]
        return None
