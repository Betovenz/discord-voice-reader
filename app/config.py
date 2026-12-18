"""ค่าตั้งต้นของบอทอ่านแชทกลุ่ม Discord อ้างอิงโครงสร้างจาก TestVoice"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Gemini Live ส่งเสียงออกที่ 24 kHz PCM16 mono
GEMINI_OUTPUT_SAMPLE_RATE = 24_000
# Discord Voice รับเสียงที่ 48 kHz PCM16 stereo (20 ms = 3840 bytes)
DISCORD_SAMPLE_RATE = 48_000
DISCORD_CHANNELS = 2
DISCORD_FRAME_BYTES = 3840

VOICES = ["Aoede", "Kore", "Leda", "Zephyr", "Puck", "Charon", "Fenrir", "Orus"]
HEYGEN_VOICES = ["vincent", "lucian", "weston", "sabrina", "nadine", "noelle"]
OPENROUTER_TTS_MODELS = [
    "fish-audio/s3-pro:free",
    "heygen/heygen-voice-1-turbo:free",
    "fish-audio/s2.1-pro",
    "fish-audio/s2.1-pro-free:free",
]
FISH_MODELS = OPENROUTER_TTS_MODELS
LIVE_MODELS = [
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-latest",
    *OPENROUTER_TTS_MODELS,
]


def is_openrouter_tts_model(model: str) -> bool:
    """ตรวจสอบว่าโมเดลที่เลือกใช้ผ่าน OpenRouter Audio Speech API หรือไม่"""
    return (
        model in OPENROUTER_TTS_MODELS
        or model.startswith("fish-audio/")
        or model.startswith("heygen/")
    )


def is_fish_model(model: str) -> bool:
    """ตรวจสอบว่าโมเดลที่เลือกใช้ผ่าน OpenRouter TTS หรือไม่ (alias เดิม)"""
    return is_openrouter_tts_model(model)

MODES: dict[str, str] = {
    "verbatim": """คุณคือผู้ช่วยอ่านข้อความแชทกลุ่ม Discord ออกเสียงให้สมาชิกในห้องเสียงฟัง
กติกาสำคัญ:
- อ่านข้อความที่ได้รับตามเนื้อหาอย่างเป็นธรรมชาติ ชัดเจน ไม่แต่งเติมข้อมูลใหม่
- ห้ามอธิบายเพิ่ม ห้ามถามกลับ และห้ามชวนคุยต่อ
- ห้ามอ่านสัญลักษณ์พิเศษหรือเครื่องหมายวรรคตอนออกเสียง
- ห้ามเติมคำลงท้ายว่า ครับ หรือ ค่ะ
- พูดด้วยน้ำเสียงเป็นกันเองและกระชับ""",
    "companion": """คุณคือเพื่อนร่วมกลุ่มใน Discord ที่ช่วยอ่านแชทกลุ่มออกเสียงและคอมเมนต์สั้นๆ อย่างเป็นกันเอง
กติกาสำคัญ:
- อ่านใจความของข้อความที่ส่งมาให้คนในห้องเสียงฟัง แล้วตอบรับหรือแซวสั้นๆ ไม่เกิน 1-2 ประโยค
- น้ำเสียงเป็นกันเอง สนุกสนานแบบเพื่อนในกลุ่ม
- ห้ามพูดยาวเป็นย่อหน้า ห้ามอ่านสัญลักษณ์พิเศษออกเสียง และห้ามลงท้ายคำว่า ครับ หรือ ค่ะ""",
}

TONES: dict[str, dict[str, str]] = {
    "calm": {
        "label": "นิ่งๆ สุขุม (ค่าเริ่มต้น)",
        "tag": "calm",
        "prompt": "ใช้น้ำเสียงนิ่ง สุขุม เรียบง่าย เป็นธรรมชาติ จังหวะพอดี ไม่ต้องตื่นเต้นหรือขึ้นเสียงสูงเกินจำเป็น",
    },
    "friendly": {
        "label": "เป็นกันเอง สบายๆ",
        "tag": "friendly",
        "prompt": "ใช้น้ำเสียงเป็นกันเอง สบายๆ นุ่มนวล เหมือนเพื่อนคุยกันปกติ",
    },
    "cheerful": {
        "label": "ร่าเริง สดใส",
        "tag": "cheerful",
        "prompt": "ใช้น้ำเสียงร่าเริง สดใส มีพลังและมีชีวิตชีวา",
    },
    "serious": {
        "label": "จริงจัง หนักแน่น",
        "tag": "serious",
        "prompt": "ใช้น้ำเสียงจริงจัง หนักแน่น ชัดถ้อยชัดคำ น่าเชื่อถือ",
    },
    "relaxed": {
        "label": "นุ่มเบา ผ่อนคลาย",
        "tag": "softly",
        "prompt": "ใช้น้ำเสียงนุ่มนวล เบาสบาย ผ่อนคลาย ช้าลงเล็กน้อย ฟังสบายหู",
    },
}


def build_system_prompt(mode: str, tone: str) -> str:
    """รวมคำสั่งโหมดการอ่านกับอารมณ์การพูดเข้าด้วยกัน"""
    base = MODES.get(mode, MODES["verbatim"])
    tone_info = TONES.get(tone, TONES["calm"])
    return f"{base}\n\nอารมณ์และน้ำเสียงในการพูด:\n- {tone_info['prompt']}"


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    discord_token: str = field(repr=False)
    google_api_key: str = field(repr=False)
    fish_api_key: str = field(repr=False)
    fish_voice_id: str
    openrouter_api_key: str = field(repr=False)
    openrouter_chat_model: str
    gemini_model: str
    gemini_chat_model: str
    default_voice: str
    default_mode: str
    default_tone: str
    read_author_name: bool
    web_ui_port: int

    def validate(self) -> list[str]:
        missing = []
        if not self.discord_token:
            missing.append("DISCORD_TOKEN")
        if not self.google_api_key and not self.openrouter_api_key:
            missing.append("GOOGLE_API_KEY (หรือ OPENROUTER_API_KEY)")
        return missing


settings = Settings(
    discord_token=os.getenv("DISCORD_TOKEN", "").strip(),
    google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
    fish_api_key=os.getenv("FISH_API_KEY", "").strip(),
    fish_voice_id=os.getenv("FISH_VOICE_ID", "").strip(),
    openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
    openrouter_chat_model=os.getenv("OPENROUTER_CHAT_MODEL", "google/gemini-3.5-flash-lite").strip()
    or "google/gemini-3.5-flash-lite",
    gemini_model=os.getenv("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview").strip(),
    gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip(),
    default_voice=os.getenv("DEFAULT_VOICE", "Aoede").strip() or "Aoede",
    default_mode=os.getenv("DEFAULT_MODE", "verbatim").strip().lower() or "verbatim",
    default_tone=os.getenv("DEFAULT_TONE", "calm").strip().lower() or "calm",
    read_author_name=_bool("READ_AUTHOR_NAME", True),
    web_ui_port=int(os.getenv("WEB_UI_PORT", "8765")),
)
