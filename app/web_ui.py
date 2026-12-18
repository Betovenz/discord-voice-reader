"""หน้าเว็บภายในเครื่องสำหรับส่งข้อความเข้าคิวเสียงของบอท"""

from __future__ import annotations

import logging
from pathlib import Path

from aiohttp import web

from .config import HEYGEN_VOICES, LIVE_MODELS, MODES, TONES, VOICES, settings

_WEB_DIR = Path(__file__).parent / "web"
log = logging.getLogger(__name__)


async def _index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(_WEB_DIR / "index.html")


async def _sessions(request: web.Request) -> web.Response:
    bot = request.app["bot"]
    items = []
    for guild_id, session in bot.sessions.items():
        guild = bot.get_guild(guild_id)
        channel = session.voice_client.channel
        if channel is None or not session.voice_client.is_connected():
            continue
        items.append(
            {
                "guild_id": str(guild_id),
                "guild_name": guild.name if guild else f"Server {guild_id}",
                "channel_name": channel.name,
                "waiting": session.queue.qsize(),
                "processing": session.current_text is not None,
                "model": session.model,
                "voice": session.voice,
                "mode": session.mode,
                "tone": session.tone,
                "speech_speed": session.speech_speed,
                "music": session.music.status_dict(),
            }
        )
    models = list(dict.fromkeys([*LIVE_MODELS, settings.gemini_model]))
    tones = [{"id": key, "label": info["label"]} for key, info in TONES.items()]
    return web.json_response(
        {
            "sessions": items,
            "models": models,
            "voices": VOICES,
            "heygen_voices": HEYGEN_VOICES,
            "modes": list(MODES.keys()),
            "tones": tones,
        }
    )


async def _update_session_settings(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except (ValueError, UnicodeDecodeError):
        return web.json_response({"error": "รูปแบบข้อมูลไม่ถูกต้อง"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "รูปแบบข้อมูลไม่ถูกต้อง"}, status=400)

    bot = request.app["bot"]
    try:
        session = bot.sessions.get(int(data.get("guild_id")))
    except (TypeError, ValueError):
        session = None
    if session is None:
        return web.json_response({"error": "ไม่พบ session ห้องเสียงที่กำลังทำงาน"}, status=404)

    model = data.get("model", session.model)
    voice = data.get("voice", session.voice)
    mode = data.get("mode", session.mode)
    tone = data.get("tone", session.tone)
    try:
        speed = float(data.get("speech_speed", session.speech_speed))
    except (TypeError, ValueError):
        return web.json_response({"error": "ค่าความเร็วเสียงไม่ถูกต้อง"}, status=400)
    allowed_models = set(LIVE_MODELS) | {settings.gemini_model}
    if model not in allowed_models:
        return web.json_response({"error": "ไม่รองรับโมเดลนี้"}, status=400)
    if voice not in set(VOICES) | set(HEYGEN_VOICES) | {"default"}:
        return web.json_response({"error": "ไม่รองรับเสียงนี้"}, status=400)
    if model.startswith("heygen/") and voice not in HEYGEN_VOICES:
        voice = HEYGEN_VOICES[0]
    elif model.startswith("fish-audio/"):
        voice = "default"
    elif not model.startswith(("heygen/", "fish-audio/")) and voice not in VOICES:
        voice = VOICES[0]
    if mode not in MODES:
        return web.json_response({"error": "ไม่รองรับรูปแบบการพูดนี้"}, status=400)
    if tone not in TONES:
        return web.json_response({"error": "ไม่รองรับอารมณ์การพูดนี้"}, status=400)
    if not 1.0 <= speed <= 1.75:
        return web.json_response({"error": "ความเร็วต้องอยู่ระหว่าง 1.00× ถึง 1.75×"}, status=400)

    previous = (session.model, session.voice, session.mode, session.tone, session.speech_speed)
    try:
        session.model = model
        session.voice = voice
        session.mode = mode
        session.tone = tone
        session.speech_speed = speed
        if (model, voice, mode, tone) != previous[:4]:
            await session.restart_engine()
    except Exception:
        log.exception("เปลี่ยนการตั้งค่าเสียงไม่สำเร็จใน guild %s", session.guild_id)
        session.model, session.voice, session.mode, session.tone, session.speech_speed = previous
        try:
            await session.restart_engine()
        except Exception:
            log.exception("กู้คืน engine เดิมไม่สำเร็จใน guild %s", session.guild_id)
        return web.json_response({"error": "เปลี่ยนโมเดลหรือเสียงไม่สำเร็จ ลองเลือกค่าเดิมหรือเริ่ม /join ใหม่"}, status=502)

    return web.json_response(
        {
            "model": session.model,
            "voice": session.voice,
            "mode": session.mode,
            "tone": session.tone,
            "speech_speed": session.speech_speed,
        }
    )


async def _speak(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except (ValueError, UnicodeDecodeError):
        return web.json_response({"error": "รูปแบบข้อมูลไม่ถูกต้อง"}, status=400)

    text = data.get("text") if isinstance(data, dict) else None
    guild_id = data.get("guild_id") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        return web.json_response({"error": "กรุณาพิมพ์ข้อความก่อนส่ง"}, status=400)
    text = text.strip()
    if len(text) > 1500:
        return web.json_response({"error": "ข้อความยาวเกิน 1,500 ตัวอักษร"}, status=400)
    try:
        session = request.app["bot"].sessions.get(int(guild_id))
    except (TypeError, ValueError):
        session = None
    if session is None or not session.voice_client.is_connected():
        return web.json_response({"error": "ไม่พบ session ห้องเสียงที่กำลังทำงาน"}, status=404)

    await session.queue.put(text)
    return web.json_response({"queued": True, "waiting": session.queue.qsize()})


async def _ask(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except (ValueError, UnicodeDecodeError):
        return web.json_response({"error": "รูปแบบข้อมูลไม่ถูกต้อง"}, status=400)

    text = data.get("text") if isinstance(data, dict) else None
    guild_id = data.get("guild_id") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        return web.json_response({"error": "กรุณาพิมพ์คำถามก่อนส่ง"}, status=400)
    text = text.strip()
    if len(text) > 1500:
        return web.json_response({"error": "ข้อความยาวเกิน 1,500 ตัวอักษร"}, status=400)
    bot = request.app["bot"]
    try:
        session = bot.sessions.get(int(guild_id))
    except (TypeError, ValueError):
        session = None
    if session is None or not session.voice_client.is_connected():
        return web.json_response({"error": "ไม่พบ session ห้องเสียงที่กำลังทำงาน"}, status=404)

    try:
        answer = await bot.chat_responder.reply(session.guild_id, "ผู้ใช้หน้าเว็บ", text)
        if not answer:
            return web.json_response({"error": "บอทยังไม่มีคำตอบ ลองถามอีกครั้ง"}, status=502)
        channel = bot.get_channel(session.text_channel_id)
        if channel is None:
            channel = await bot.fetch_channel(session.text_channel_id)
        await channel.send(answer[:1900])
        await session.queue.put(answer)
    except Exception:
        log.exception("ตอบคำถามจากหน้าเว็บไม่สำเร็จ")
        return web.json_response({"error": "ส่งคำตอบไม่สำเร็จ ตรวจสอบสิทธิ์ของบอทแล้วลองอีกครั้ง"}, status=502)

    return web.json_response({"answer": answer, "waiting": session.queue.qsize()})


async def _music_play(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except (ValueError, UnicodeDecodeError):
        return web.json_response({"error": "รูปแบบข้อมูลไม่ถูกต้อง"}, status=400)

    query = data.get("query") if isinstance(data, dict) else None
    guild_id = data.get("guild_id") if isinstance(data, dict) else None
    if not isinstance(query, str) or not query.strip():
        return web.json_response({"error": "กรุณาพิมพ์ชื่อเพลงหรือลิงก์ก่อน"}, status=400)
    query = query.strip()
    try:
        session = request.app["bot"].sessions.get(int(guild_id))
    except (TypeError, ValueError):
        session = None
    if session is None or not session.voice_client.is_connected():
        return web.json_response({"error": "ไม่พบ session ห้องเสียงที่กำลังทำงาน"}, status=404)

    try:
        tracks = await session.music.enqueue(query, requested_by="หน้าเว็บ")
    except Exception as exc:
        log.exception("ค้นหา/เปิดเพลงไม่สำเร็จ")
        return web.json_response({"error": f"เปิดเพลงไม่สำเร็จ: {exc}"}, status=502)

    if not tracks:
        return web.json_response({"error": "ไม่พบเพลงหรือเพลย์ลิสต์ที่ค้นหา"}, status=404)

    return web.json_response(
        {
            "count": len(tracks),
            "first_title": tracks[0].title,
            "music": session.music.status_dict(),
        }
    )


async def _music_control(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except (ValueError, UnicodeDecodeError):
        return web.json_response({"error": "รูปแบบข้อมูลไม่ถูกต้อง"}, status=400)

    action = data.get("action") if isinstance(data, dict) else None
    guild_id = data.get("guild_id") if isinstance(data, dict) else None
    try:
        session = request.app["bot"].sessions.get(int(guild_id))
    except (TypeError, ValueError):
        session = None
    if session is None or not session.voice_client.is_connected():
        return web.json_response({"error": "ไม่พบ session ห้องเสียงที่กำลังทำงาน"}, status=404)

    if action == "pause":
        state = session.music.pause_or_resume()
    elif action == "stop":
        session.music.stop()
        state = "stopped"
    elif action == "back":
        state = "backed" if session.music.back() else "no_history"
    elif action == "skip":
        state = "skipped" if session.music.skip() else "idle"
    else:
        return web.json_response({"error": "คำสั่งควบคุมเพลงไม่ถูกต้อง"}, status=400)

    return web.json_response({"state": state, "music": session.music.status_dict()})


def create_web_app(bot) -> web.Application:
    app = web.Application(client_max_size=16 * 1024)
    app["bot"] = bot
    app.router.add_get("/", _index)
    app.router.add_get("/api/sessions", _sessions)
    app.router.add_post("/api/session-settings", _update_session_settings)
    app.router.add_post("/api/speak", _speak)
    app.router.add_post("/api/ask", _ask)
    app.router.add_post("/api/music/play", _music_play)
    app.router.add_post("/api/music/control", _music_control)
    return app


async def start_web_ui(bot) -> web.AppRunner:
    runner = web.AppRunner(create_web_app(bot), access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", settings.web_ui_port)
    await site.start()
    return runner
