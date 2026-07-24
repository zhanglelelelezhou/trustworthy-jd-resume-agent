from __future__ import annotations

import re

import fitz

from .domain import PdfRenderSettings


RENDER_POLICY_VERSION = "m3-text-layer-a4-v1"
UNREVIEWED_LABEL = "未复审草稿 / UNREVIEWED DRAFT"
_FONT_RESOURCE_NAME = "ResumeCJK"
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_A4_RECT = fitz.Rect(0, 0, 595.2756, 841.8898)


def _safe_pdf_text(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    return _CONTROL_CHARACTERS.sub("", normalized)


def _wrap_line(
    value: str,
    *,
    font: fitz.Font,
    font_size: float,
    max_width: float,
) -> list[str]:
    if not value:
        return [""]

    wrapped: list[str] = []
    current = ""
    for character in value:
        candidate = current + character
        if current and font.text_length(candidate, fontsize=font_size) > max_width:
            wrapped.append(current.rstrip())
            current = character.lstrip() if character.isspace() else character
        else:
            current = candidate
    if current or not wrapped:
        wrapped.append(current.rstrip())
    return wrapped


def render_text_layer_a4_pdf(
    resume_text: str,
    settings: PdfRenderSettings,
    *,
    unreviewed: bool,
) -> bytes:
    """Render a simple, one-column A4 PDF with embedded searchable text."""

    safe_text = _safe_pdf_text(resume_text)
    if not safe_text.strip():
        raise ValueError("PDF 输出文本不能为空。")

    font = fitz.Font(fontname="china-s")
    page_rect = _A4_RECT
    content_width = page_rect.width - settings.margin_left_pt - settings.margin_right_pt
    content_bottom = page_rect.height - settings.margin_bottom_pt
    line_height = settings.font_size_pt * settings.line_spacing
    if content_width <= 0 or content_bottom <= settings.margin_top_pt + line_height:
        raise ValueError("PDF 页边距没有留下有效的正文区域。")

    source_lines = safe_text.split("\n")
    if unreviewed:
        source_lines = [UNREVIEWED_LABEL, "", *source_lines]
    rendered_lines = [
        wrapped
        for source_line in source_lines
        for wrapped in _wrap_line(
            source_line,
            font=font,
            font_size=settings.font_size_pt,
            max_width=content_width,
        )
    ]

    document = fitz.open()
    try:
        page: fitz.Page | None = None
        baseline = 0.0
        for line in rendered_lines:
            if page is None or baseline > content_bottom:
                page = document.new_page(width=page_rect.width, height=page_rect.height)
                page.insert_font(fontname=_FONT_RESOURCE_NAME, fontbuffer=font.buffer)
                baseline = settings.margin_top_pt + settings.font_size_pt
            page.insert_text(
                (settings.margin_left_pt, baseline),
                line,
                fontname=_FONT_RESOURCE_NAME,
                fontsize=settings.font_size_pt,
                color=(0, 0, 0),
            )
            baseline += line_height

        document.set_metadata(
            {
                "title": "Unreviewed Resume Draft" if unreviewed else "Approved Resume",
                "subject": "Text-layer A4 resume",
                "keywords": "resume, ATS, A4",
                "creator": "JD Resume Agent",
                "producer": f"JD Resume Agent {RENDER_POLICY_VERSION}",
            }
        )
        document.subset_fonts(verbose=False)
        return document.tobytes(garbage=4, deflate=True, clean=True)
    finally:
        document.close()
