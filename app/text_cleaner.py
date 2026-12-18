"""ทำความสะอาดข้อความแชท Discord ให้อ่านออกเสียงได้เป็นธรรมชาติ"""

from __future__ import annotations

import re

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_CUSTOM_EMOJI_RE = re.compile(r"<a?:([a-zA-Z0-9_]+):\d+>")
_RAW_MENTION_RE = re.compile(r"<[@#][!&]?\d+>")
_MARKDOWN_RE = re.compile(r"[*_~`|]+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_message_text(
    text: str,
    *,
    author_name: str,
    attachment_count: int = 0,
    read_author: bool = True,
) -> str | None:
    """แปลงข้อความดิบจาก Discord เป็นข้อความพร้อมอ่านออกเสียง (คืน None ถ้าไม่มีอะไรให้อ่าน)"""
    cleaned = _CUSTOM_EMOJI_RE.sub(r" \1 ", text)
    cleaned = _URL_RE.sub(" ลิงก์ ", cleaned)
    cleaned = _RAW_MENTION_RE.sub("", cleaned)
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        if attachment_count > 0:
            cleaned = "ส่งไฟล์แนบ"
        else:
            return None
    elif attachment_count > 0:
        cleaned = f"{cleaned} และส่งไฟล์แนบ"

    if len(cleaned) > 400:
        cleaned = f"{cleaned[:400]} ... ข้อความยาวเกินไป"

    if read_author:
        return f"{author_name} พิมพ์ว่า {cleaned}"
    return cleaned
