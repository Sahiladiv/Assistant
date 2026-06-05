"""
Vision Service
──────────────
Uses a vision-capable model to generate descriptions of figures,
charts, and diagrams extracted from research papers.
"""

import base64
import logging

from openai import AsyncOpenAI

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

SYSTEM_PROMPT = """You are an expert at analyzing figures, charts, tables, and 
diagrams from academic research papers. Given an image extracted from a research 
paper, provide a detailed, factual description that captures:

1. The type of visualization (bar chart, line graph, architecture diagram, table, etc.)
2. The key data, trends, or relationships shown
3. Axis labels, legends, and any numerical values visible
4. The main takeaway or finding the figure communicates

Keep the description concise but information-dense (150-300 words).
If a caption is provided, incorporate it into your understanding but don't simply repeat it.
"""


async def describe_image(
    image_bytes: bytes,
    image_ext: str = "png",
    caption: str | None = None,
    section_header: str | None = None,
) -> str:
    """Generate a text description of a paper figure using a vision model."""

    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    mime_type = f"image/{image_ext}" if image_ext != "jpg" else "image/jpeg"

    user_content = []

    # Add context
    context_parts = []
    if section_header:
        context_parts.append(f"Section: {section_header}")
    if caption:
        context_parts.append(f"Caption: {caption}")

    if context_parts:
        user_content.append({
            "type": "text",
            "text": "Context:\n" + "\n".join(context_parts) + "\n\nDescribe this figure:",
        })
    else:
        user_content.append({
            "type": "text",
            "text": "Describe this figure from a research paper:",
        })

    user_content.append({
        "type": "image_url",
        "image_url": {
            "url": f"data:{mime_type};base64,{b64_image}",
            "detail": "high",
        },
    })

    try:
        response = await client.chat.completions.create(
            model=settings.VISION_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            max_tokens=500,
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Vision API error: {e}")
        return f"[Image description unavailable: {str(e)[:100]}]"
