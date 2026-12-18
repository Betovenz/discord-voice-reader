"""สร้างคำตอบข้อความสั้น ๆ สำหรับโหมดตอบแชท"""

from __future__ import annotations

import asyncio
import re

import aiohttp
from google import genai
from google.genai import types

from .config import settings

_QUESTION_KEYWORD_RE = re.compile(r"^ตอบคำถาม(?:\s+|$)(.*)$", re.DOTALL)


def extract_question_query(text: str) -> str | None:
    """ดึงคำถามจากข้อความที่ขึ้นต้นด้วย 'ตอบคำถาม' (คืน None ถ้าไม่ใช่คำสั่งถาม)"""
    match = _QUESTION_KEYWORD_RE.match(text.strip())
    if not match:
        return None
    body = match.group(1).strip()
    return body or None


class ChatResponder:
    _OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self) -> None:
        self._client = (
            genai.Client(api_key=settings.google_api_key)
            if settings.google_api_key
            else None
        )
        self._http: aiohttp.ClientSession | None = None
        self._history: dict[int, list[dict[str, str]]] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self._system_instruction = (
            "คุณเป็นผู้ช่วยอัจฉริยะในกลุ่ม Discord ที่คุยภาษาไทยอย่างเป็นธรรมชาติ สุภาพ และมีสาระ "
            "เมื่อมีคนถามคำถาม (เช่น ความรู้ทั่วไป โหราศาสตร์ วิธีทำ หรือคำอธิบายเรื่องต่างๆ) "
            "ให้ตอบจริงจัง ตรงประเด็น ให้ข้อมูลครบถ้วน ชัดเจน และเป็นระบบ อธิบายให้เข้าใจง่ายโดยไม่ตัดทอนสาระสำคัญ "
            "แต่หากเป็นข้อความทักทายหรือคุยเล่นทั่วไปที่ไม่ใช่คำถาม ให้ตอบรับอย่างเป็นกันเองและกระชับ "
            "ห้ามใช้คำลงท้ายว่า ครับ หรือ ค่ะ "
            "อย่าอ้างว่าทำสิ่งใดใน Discord หรือเข้าถึงข้อมูลที่ไม่มีในบทสนทนา"
        )

    async def _reply_openrouter(
        self, history: list[dict[str, str]], prompt: str
    ) -> str:
        if self._http is None:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=45))
        messages = [
            {"role": "system", "content": self._system_instruction},
            *history,
            {"role": "user", "content": prompt},
        ]
        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.openrouter_chat_model,
            "messages": messages,
            "temperature": 0.6,
            "max_tokens": 800,
        }
        async with self._http.post(
            self._OPENROUTER_URL, headers=headers, json=payload
        ) as resp:
            data = await resp.json()
            if resp.status >= 400:
                msg = (data.get("error") or {}).get("message") or str(data)
                raise RuntimeError(f"OpenRouter error ({resp.status}): {msg}")
            choices = data.get("choices") or []
            if not choices:
                return ""
            return str((choices[0].get("message") or {}).get("content") or "").strip()

    async def _reply_gemini(
        self, history: list[dict[str, str]], prompt: str
    ) -> str:
        if self._client is None:
            raise RuntimeError("ยังไม่ได้ตั้งค่า GOOGLE_API_KEY หรือ OPENROUTER_API_KEY")
        contents = [
            types.Content(
                role="model" if item["role"] == "assistant" else "user",
                parts=[types.Part(text=item["content"])],
            )
            for item in history
        ]
        contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
        response = await self._client.aio.models.generate_content(
            model=settings.gemini_chat_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self._system_instruction,
                temperature=0.6,
                max_output_tokens=800,
            ),
        )
        return (response.text or "").strip()

    async def reply(self, guild_id: int, author_name: str, message: str) -> str:
        lock = self._locks.setdefault(guild_id, asyncio.Lock())
        async with lock:
            history = self._history.setdefault(guild_id, [])
            prompt = f"{author_name}: {message}"
            if settings.openrouter_api_key:
                answer = await self._reply_openrouter(history, prompt)
            else:
                answer = await self._reply_gemini(history, prompt)
            if answer:
                history.extend(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ]
                )
                del history[:-24]
            return answer

    async def close(self) -> None:
        if self._http is not None:
            await self._http.close()
            self._http = None
        if self._client is not None:
            await self._client.aio.aclose()
            self._client.close()
