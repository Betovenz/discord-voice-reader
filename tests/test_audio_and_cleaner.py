"""ทดสอบตัวแปลงเสียง 24kHz->48kHz และตัวทำความสะอาดข้อความ Discord"""

from __future__ import annotations

import numpy as np

from app.audio import StreamingPCMAudioSource, pcm24k_mono_to_48k_stereo
from app.config import DISCORD_FRAME_BYTES
from app.text_cleaner import clean_message_text


def test_pcm24k_mono_to_48k_stereo_length_and_channels() -> None:
    # 100 samples @ 24kHz mono (200 bytes) -> 200 samples @ 48kHz stereo (800 bytes)
    mono = np.arange(100, dtype=np.int16)
    out = pcm24k_mono_to_48k_stereo(mono.tobytes())
    assert len(out) == 800

    stereo = np.frombuffer(out, dtype=np.int16).reshape(-1, 2)
    assert stereo.shape == (200, 2)
    assert np.array_equal(stereo[:, 0], stereo[:, 1])


def test_pcm24k_mono_to_48k_stereo_handles_empty_and_odd_bytes() -> None:
    assert pcm24k_mono_to_48k_stereo(b"") == b""
    assert pcm24k_mono_to_48k_stereo(b"\x01") == b""
    # 3 bytes -> 1 sample (2 bytes) -> 2 stereo frames (8 bytes)
    out = pcm24k_mono_to_48k_stereo(b"\x10\x00\xff")
    assert len(out) == 8


def test_streaming_source_reads_exact_frames_and_finishes() -> None:
    src = StreamingPCMAudioSource()
    # 960 samples @ 24kHz mono = 1920 bytes -> 1920 samples @ 48kHz stereo = 7680 bytes (2 frames)
    mono = np.full(960, 1000, dtype=np.int16).tobytes()
    src.push_pcm24k_mono(mono)
    src.mark_finished()

    frame1 = src.read()
    frame2 = src.read()
    frame3 = src.read()

    assert len(frame1) == DISCORD_FRAME_BYTES
    assert len(frame2) == DISCORD_FRAME_BYTES
    assert frame3 == b""


def test_clean_message_text_basic() -> None:
    result = clean_message_text(
        "สวัสดี **ทุกคน** ดูนี่สิ https://example.com/abc <:smile:123456>",
        author_name="เบส",
    )
    assert result == "เบส พิมพ์ว่า สวัสดี ทุกคน ดูนี่สิ ลิงก์ smile"


def test_clean_message_text_attachments_only() -> None:
    result = clean_message_text("", author_name="มิน", attachment_count=2)
    assert result == "มิน พิมพ์ว่า ส่งไฟล์แนบ"


def test_clean_message_text_empty_returns_none() -> None:
    assert clean_message_text("   ", author_name="มิน", attachment_count=0) is None
