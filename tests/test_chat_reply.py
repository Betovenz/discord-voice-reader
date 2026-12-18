"""ทดสอบการแยกคีย์เวิร์ดถามคำถาม"""

from __future__ import annotations

import asyncio

import numpy as np

from app.audio import pcm_mono_to_48k_stereo
from app.chat_reply import extract_question_query
from app.config import is_fish_model
from app.engine import FishAudioEngine


def test_extract_question_query() -> None:
    assert (
        extract_question_query("ตอบคำถาม บ้าน 7 อยู่ราศีมีนเป็นคนยังไง")
        == "บ้าน 7 อยู่ราศีมีนเป็นคนยังไง"
    )
    assert extract_question_query("ตอบคำถาม   1+1 เท่ากับเท่าไหร่") == "1+1 เท่ากับเท่าไหร่"
    assert extract_question_query("ตอบคำถาม") is None
    assert extract_question_query("บ้าน 7 อยู่ราศีมีนเป็นคนยังไง") is None


def test_fish_model_and_48k_audio() -> None:
    assert is_fish_model("fish-audio/s3-pro:free") is True
    assert is_fish_model("heygen/heygen-voice-1-turbo:free") is True
    assert is_fish_model("fish-audio/s2.1-pro") is True
    assert is_fish_model("fish-audio/s2.1-pro-free:free") is True
    assert is_fish_model("gemini-3.1-flash-live-preview") is False

    mono = np.array([100, -100, 200, -200], dtype=np.int16).tobytes()
    stereo = np.frombuffer(
        pcm_mono_to_48k_stereo(mono, source_rate=48_000, speed=1.0), dtype=np.int16
    )
    assert len(stereo) == 8

    async def _run() -> None:
        eng = FishAudioEngine(api_key="", model="fish-audio/s2.1-pro")
        events = [ev async for ev in eng.speak_text("ทดสอบ")]
        assert len(events) == 1
        assert events[0].type == "error"

    asyncio.run(_run())
