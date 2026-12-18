"""เครื่องยนต์เสียง Gemini Live API (ดัดแปลงจาก TestVoice/app/engines/gemini_live.py)"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import AsyncIterator

import aiohttp
from google import genai
from google.genai import types
from google.genai.errors import APIError
from websockets.exceptions import ConnectionClosed

log = logging.getLogger(__name__)

_CLOSED_ERRORS = (ConnectionClosed, ConnectionError, asyncio.CancelledError)


@dataclass(frozen=True)
class EngineEvent:
    type: str
    data: dict = field(default_factory=dict)
    audio: bytes | None = None


class GeminiLiveEngine:
    """เชื่อมต่อ Gemini Live API เพื่อแปลงข้อความแชทเป็นเสียงพูดภาษาไทยแบบสตรีม"""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        system_prompt: str,
        voice: str,
        language_code: str = "th-TH",
        temperature: float = 0.6,
    ) -> None:
        # Match the Gemini Live setup used by the supplied VoiceChatMic project.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1alpha"),
        )
        self._model = model
        self._closing = False
        self._base = dict(
            response_modalities=["AUDIO"],
            temperature=temperature,
            system_instruction=types.Content(
                role="user", parts=[types.Part(text=system_prompt)]
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                ),
                language_code=language_code,
            ),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )
        self._cm = None
        self._session = None

    def _build_config(self) -> types.LiveConnectConfig:
        return types.LiveConnectConfig(
            **self._base,
        )

    async def _open(self) -> None:
        self._cm = self._client.aio.live.connect(
            model=self._model, config=self._build_config()
        )
        self._session = await self._cm.__aenter__()

    async def _shutdown(self, *exc_info) -> None:
        if self._cm is None:
            return
        try:
            await self._cm.__aexit__(*exc_info)
        except Exception:
            log.debug("ปิด session ของ Gemini Live ไม่สำเร็จ", exc_info=True)
        finally:
            self._cm = None
            self._session = None

    async def reconnect(self) -> bool:
        """ต่อสายกลับด้วย handle เดิมเมื่อการเชื่อมต่อหลุด"""
        await self._shutdown(None, None, None)
        for attempt in range(3):
            try:
                await self._open()
                log.info("ต่อสาย Gemini Live กลับสำเร็จ (ครั้งที่ %d)", attempt + 1)
                return True
            except Exception:
                log.warning("ต่อสาย Gemini Live ไม่สำเร็จ ครั้งที่ %d", attempt + 1, exc_info=True)
                await asyncio.sleep(0.5 * (attempt + 1))
        return False

    async def __aenter__(self) -> "GeminiLiveEngine":
        await self._open()
        return self

    async def __aexit__(self, *exc_info) -> None:
        self._closing = True
        await self._shutdown(*exc_info)

    async def speak_text(self, text: str) -> AsyncIterator[EngineEvent]:
        """ส่งข้อความให้ Gemini Live พูด แล้วสตรีมเสียงกลับมาจนจบตาพูด"""
        for attempt in range(2):
            if self._session is None:
                if not await self.reconnect():
                    yield EngineEvent("error", {"message": "ไม่สามารถเชื่อมต่อ Gemini Live ได้"})
                    return

            received_audio = False
            try:
                await self._session.send_realtime_input(text=text)
                async for msg in self._session.receive():
                    sc = msg.server_content
                    if sc is not None:
                        if sc.output_transcription is not None:
                            out_text = sc.output_transcription.text or ""
                            if out_text:
                                yield EngineEvent("bot_text", {"text": out_text})

                        if sc.model_turn is not None:
                            for part in sc.model_turn.parts or []:
                                blob = part.inline_data
                                if blob is not None and blob.data:
                                    received_audio = True
                                    yield EngineEvent("audio", audio=blob.data)

                        if sc.turn_complete:
                            yield EngineEvent("turn_complete")
                            return

                    if msg.go_away is not None:
                        log.info("Gemini Live แจ้ง go_away จะต่อสายใหม่หลังจบตาพูด")
                return
            except (*_CLOSED_ERRORS, APIError) as exc:
                if self._closing:
                    return
                log.warning("สาย Gemini Live หลุดระหว่างพูด (%s), กำลังต่อสายใหม่...", exc)
                if await self.reconnect():
                    if not received_audio and attempt == 0:
                        continue
                    yield EngineEvent("reconnected")
                    return
                yield EngineEvent("error", {"message": "สาย Gemini Live หลุดและต่อกลับไม่สำเร็จ"})
                return


class OpenRouterTTSEngine:
    """เชื่อมต่อ Fish Audio / HeyGen ผ่าน OpenRouter Audio Speech API เพื่อแปลงข้อความเป็นเสียงพูด PCM16"""

    _ENDPOINT = "https://openrouter.ai/api/v1/audio/speech"
    _HEYGEN_VOICES = {"vincent", "lucian", "weston", "sabrina", "nadine", "noelle"}

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "fish-audio/s3-pro:free",
        voice: str = "",
        tone_tag: str = "calm",
        reference_id: str = "",
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model.strip() or "fish-audio/s3-pro:free"
        self._voice = voice.strip()
        self._tone_tag = tone_tag.strip()
        self._reference_id = reference_id.strip()
        self._sample_rate = 44_100 if self._model.startswith("heygen/") else 24_000
        self._http: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "OpenRouterTTSEngine":
        if not self._api_key:
            raise ValueError("กรุณาตั้งค่า OPENROUTER_API_KEY ในไฟล์ .env ก่อนใช้งานโมเดลเสียง OpenRouter")
        self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
        return self

    async def __aexit__(self, *exc_info) -> None:
        if self._http is not None:
            await self._http.close()
            self._http = None

    async def speak_text(self, text: str) -> AsyncIterator[EngineEvent]:
        if not self._api_key:
            yield EngineEvent("error", {"message": "ยังไม่ได้ตั้งค่า OPENROUTER_API_KEY ใน .env"})
            return
        if self._http is None:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        input_text = text.strip()
        if (
            self._model.startswith("fish-audio/")
            and self._tone_tag
            and not input_text.startswith("[")
        ):
            input_text = f"[{self._tone_tag}] {input_text}"

        payload: dict = {
            "model": self._model,
            "input": input_text,
            "response_format": "pcm",
        }
        if self._model.startswith("heygen/"):
            payload["voice"] = (
                self._voice if self._voice in self._HEYGEN_VOICES else "vincent"
            )
        elif self._model.startswith("fish-audio/"):
            payload["provider"] = {"only": ["fish-audio"]}

        try:
            async with self._http.post(self._ENDPOINT, headers=headers, json=payload) as resp:
                if resp.status >= 400:
                    detail = (await resp.text())[:300]
                    yield EngineEvent(
                        "error",
                        {"message": f"OpenRouter TTS error ({resp.status}): {detail}"},
                    )
                    return

                leftover = b""
                async for chunk in resp.content.iter_chunked(8192):
                    if not chunk:
                        continue
                    data = leftover + chunk
                    usable = len(data) - (len(data) % 2)
                    leftover = data[usable:]
                    if usable > 0:
                        yield EngineEvent(
                            "audio",
                            {"sample_rate": self._sample_rate},
                            audio=data[:usable],
                        )
                yield EngineEvent("turn_complete")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield EngineEvent("error", {"message": f"OpenRouter TTS เชื่อมต่อไม่สำเร็จ: {exc}"})


FishAudioEngine = OpenRouterTTSEngine
