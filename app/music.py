"""ระบบค้นหาและเล่นเพลงจาก YouTube / Playlist ด้วย yt-dlp และ FFmpeg"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
from collections import deque
from dataclasses import dataclass

import discord
import yt_dlp

log = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_KEYWORD_RE = re.compile(r"^เปิดเพลง(?:\s+|$)(.*)$", re.IGNORECASE | re.DOTALL)
_CANCEL_RE = re.compile(
    r"^(?:ยกเลิก|ๆ)+(?:\s*(?:นะ|ได้เลย|ที|หน่อย|เลย|เถอะ))*\s*$"
)
_DURATION_RE = re.compile(r"^ขอดูความยาวคลิป(?:\s*(?:หน่อย|ที|ด้วย|นะ))*\s*$")
_SEEK_RE = re.compile(
    r"^ข้ามไป\s+(\d+(?:[.:]\d{1,2}){0,2})(?:\s*(?:นะ|หน่อย|ที|เลย))*\s*$"
)
_TRAILING_FILLER_RE = re.compile(
    r"(?:\s+(?:ให้หน่อย|หน่อยครับ|หน่อยค่ะ|หน่อย|ทีครับ|ทีค่ะ|ที|ด้วยครับ|ด้วยค่ะ|ด้วย|ครับ|ค่ะ|นะ))+\s*$"
)

FFMPEG_BEFORE_OPTIONS = (
    "-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5"
)
FFMPEG_OPTIONS = "-vn"


@dataclass(frozen=True)
class Track:
    """ข้อมูลเพลงแต่ละรายการในคิว"""

    title: str
    webpage_url: str
    duration: int | None = None
    requested_by: str = ""


def extract_music_query(text: str) -> str | None:
    """ดึงชื่อเพลงหรือลิงก์จากข้อความที่ขึ้นต้นด้วย 'เปิดเพลง' (คืน None ถ้าไม่ใช่คำสั่งเพลง)"""
    stripped = text.strip()
    match = _KEYWORD_RE.match(stripped)
    if not match:
        return None

    body = match.group(1).strip()
    if not body:
        return None

    url_match = _URL_RE.search(body)
    if url_match:
        return url_match.group(0).rstrip(".,)>]}")

    cleaned = _TRAILING_FILLER_RE.sub("", body).strip()
    return cleaned or body


def is_cancel_music_command(text: str) -> bool:
    """ตรวจสอบว่าเป็นคำสั่งยกเลิก/ปิดเพลงหรือไม่"""
    return bool(_CANCEL_RE.match(text.strip()))


def is_duration_command(text: str) -> bool:
    """ตรวจสอบว่าเป็นคำสั่งขอดูความยาวคลิปหรือไม่"""
    return bool(_DURATION_RE.match(text.strip()))


def parse_seek_seconds(text: str) -> int | None:
    """ดึงเวลาเป้าหมาย (วินาที) จากคำสั่ง 'ข้ามไป <เวลา>' เช่น 04.21 หรือ 04:21"""
    match = _SEEK_RE.match(text.strip())
    if not match:
        return None
    raw = match.group(1).replace(".", ":")
    parts = [int(p) for p in raw.split(":")]
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        minutes, seconds = parts
        if seconds >= 60:
            return None
        return minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = parts
        if minutes >= 60 or seconds >= 60:
            return None
        return hours * 3600 + minutes * 60 + seconds
    return None


def format_timestamp(seconds: int | None) -> str:
    """แปลงวินาทีเป็นรูปแบบ MM:SS หรือ H:MM:SS"""
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _normalize_entry_url(entry: dict) -> str | None:
    url = entry.get("webpage_url") or entry.get("url")
    if not url:
        return None
    if not str(url).startswith(("http://", "https://")):
        return f"https://www.youtube.com/watch?v={url}"
    return str(url)


def _resolve_tracks_sync(query: str, requested_by: str = "") -> list[Track]:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "default_search": "ytsearch1",
        "playlistend": 50,
    }
    target = query if _URL_RE.match(query) else f"ytsearch1:{query}"
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(target, download=False)

    if not info:
        return []

    entries = info.get("entries")
    if entries is not None:
        tracks: list[Track] = []
        for entry in entries:
            if not entry:
                continue
            url = _normalize_entry_url(entry)
            if not url:
                continue
            tracks.append(
                Track(
                    title=str(entry.get("title") or "ไม่ทราบชื่อเพลง"),
                    webpage_url=url,
                    duration=int(entry["duration"]) if entry.get("duration") else None,
                    requested_by=requested_by,
                )
            )
        return tracks

    url = _normalize_entry_url(info)
    if not url:
        return []
    return [
        Track(
            title=str(info.get("title") or query),
            webpage_url=url,
            duration=int(info["duration"]) if info.get("duration") else None,
            requested_by=requested_by,
        )
    ]


def _resolve_stream_sync(webpage_url: str) -> tuple[str, str, int | None]:
    ydl_opts = {
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(webpage_url, download=False)
    if not info or not info.get("url"):
        raise RuntimeError("ไม่พบสตรีมเสียงจากลิงก์นี้")
    duration = int(info["duration"]) if info.get("duration") else None
    return str(info["url"]), str(info.get("title") or "ไม่ทราบชื่อเพลง"), duration


async def resolve_tracks(query: str, requested_by: str = "") -> list[Track]:
    """ค้นหาเพลงหรือดึงรายการเพลงจากเพลย์ลิสต์แบบไม่บล็อก event loop"""
    return await asyncio.to_thread(_resolve_tracks_sync, query, requested_by)


class MusicPlayer:
    """ตัวจัดการคิวเพลงและปุ่มควบคุม (Play / Pause / Stop / Back / Skip) ต่อเซิร์ฟเวอร์"""

    def __init__(
        self,
        *,
        guild_id: int,
        voice_client: discord.VoiceClient,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.guild_id = guild_id
        self.voice_client = voice_client
        self.loop = loop
        self.queue: deque[Track] = deque()
        self.history: list[Track] = []
        self.current: Track | None = None
        self._is_paused = False
        self._stop_requested = False
        self._skip_requested = False
        self._back_requested = False
        self._seek_requested = False
        self._pending_seek = 0
        self._seek_offset = 0.0
        self._started_at = 0.0
        self._paused_at: float | None = None
        self._paused_total = 0.0
        self._worker_task: asyncio.Task | None = None

    @property
    def is_active(self) -> bool:
        return self.current is not None or (
            self._worker_task is not None and not self._worker_task.done()
        )

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    def status_dict(self) -> dict:
        return {
            "playing": self.current is not None and not self._is_paused,
            "paused": self._is_paused,
            "active": self.is_active,
            "current": (
                {
                    "title": self.current.title,
                    "url": self.current.webpage_url,
                    "requested_by": self.current.requested_by,
                }
                if self.current
                else None
            ),
            "queue_count": len(self.queue),
            "queue_preview": [t.title for t in list(self.queue)[:5]],
            "can_back": bool(self.history),
        }

    def _ensure_worker(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(
                self._worker(), name=f"music-worker-{self.guild_id}"
            )

    async def enqueue(self, query: str, requested_by: str = "") -> list[Track]:
        """ค้นหาเพลง/เพลย์ลิสต์แล้วเพิ่มเข้าคิว"""
        tracks = await resolve_tracks(query, requested_by=requested_by)
        if not tracks:
            return []
        self.queue.extend(tracks)
        self._stop_requested = False
        self._ensure_worker()
        return tracks

    def elapsed_seconds(self) -> int:
        """คืนเวลาที่เล่นไปแล้วของเพลงปัจจุบัน (วินาที)"""
        if self.current is None or self._started_at <= 0:
            return 0
        end_ref = self._paused_at if self._paused_at is not None else time.monotonic()
        elapsed = self._seek_offset + (end_ref - self._started_at - self._paused_total)
        return max(0, int(elapsed))

    def pause_or_resume(self) -> str:
        """สลับหยุดชั่วคราว / เล่นต่อ"""
        if self.voice_client.is_playing():
            self.voice_client.pause()
            self._is_paused = True
            self._paused_at = time.monotonic()
            return "paused"
        if self.voice_client.is_paused():
            self.voice_client.resume()
            self._is_paused = False
            if self._paused_at is not None:
                self._paused_total += time.monotonic() - self._paused_at
                self._paused_at = None
            return "resumed"
        return "idle"

    def seek(self, seconds: int) -> bool:
        """กรอเพลง/คลิปปัจจุบันไปยังเวลาที่กำหนด (วินาที)"""
        if self.current is None or seconds < 0:
            return False
        if self.current.duration is not None and seconds >= self.current.duration:
            return False
        self._pending_seek = seconds
        self._seek_requested = True
        self._is_paused = False
        self._paused_at = None
        self.queue.appendleft(self.current)
        if self.voice_client.is_playing() or self.voice_client.is_paused():
            self.voice_client.stop()
        else:
            self._stop_requested = False
            self._ensure_worker()
        return True

    def skip(self) -> bool:
        """ข้ามเพลงปัจจุบันไปยังเพลงถัดไปในคิว"""
        if self.current is None:
            return False
        self._skip_requested = True
        self._is_paused = False
        if self.voice_client.is_playing() or self.voice_client.is_paused():
            self.voice_client.stop()
        return True

    def back(self) -> bool:
        """ย้อนกลับไปเล่นเพลงก่อนหน้า"""
        if not self.history:
            return False
        prev_track = self.history.pop()
        if self.current is not None:
            self.queue.appendleft(self.current)
        self.queue.appendleft(prev_track)
        self._is_paused = False
        if self.voice_client.is_playing() or self.voice_client.is_paused():
            self._back_requested = True
            self.voice_client.stop()
        else:
            self._stop_requested = False
            self._ensure_worker()
        return True

    def stop(self) -> None:
        """หยุดเล่นเพลงและล้างคิวเพลงทั้งหมด"""
        self._stop_requested = True
        self.queue.clear()
        self.current = None
        self._is_paused = False
        if self.voice_client.is_playing() or self.voice_client.is_paused():
            self.voice_client.stop()

    async def shutdown(self) -> None:
        """ปิดตัวเล่นเพลงเมื่อออกจากห้องเสียง"""
        self.stop()
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def _worker(self) -> None:
        ffmpeg_exec = shutil.which("ffmpeg") or "ffmpeg"
        while self.queue and not self._stop_requested:
            if not self.voice_client.is_connected():
                break

            track = self.queue.popleft()
            start_seconds = self._pending_seek
            self._pending_seek = 0
            self.current = track
            self._skip_requested = False
            self._back_requested = False
            self._seek_requested = False
            self._is_paused = False
            self._seek_offset = float(start_seconds)
            self._started_at = 0.0
            self._paused_at = None
            self._paused_total = 0.0

            try:
                stream_url, resolved_title, resolved_duration = await asyncio.to_thread(
                    _resolve_stream_sync, track.webpage_url
                )
                track = Track(
                    title=resolved_title or track.title,
                    webpage_url=track.webpage_url,
                    duration=resolved_duration if resolved_duration is not None else track.duration,
                    requested_by=track.requested_by,
                )
                self.current = track

                if self._stop_requested or not self.voice_client.is_connected():
                    break

                # ถ้า TTS กำลังพูดอยู่ ให้หยุดชั่วคราวก่อนเริ่มเล่นเพลง
                if self.voice_client.is_playing() or self.voice_client.is_paused():
                    self.voice_client.stop()

                done_event = asyncio.Event()

                def _after_track(err: Exception | None) -> None:
                    if err:
                        log.error("Music playback error: %s", err)
                    self.loop.call_soon_threadsafe(done_event.set)

                before_opts = (
                    f"-ss {start_seconds} {FFMPEG_BEFORE_OPTIONS}"
                    if start_seconds > 0
                    else FFMPEG_BEFORE_OPTIONS
                )
                source = discord.FFmpegPCMAudio(
                    stream_url,
                    executable=ffmpeg_exec,
                    before_options=before_opts,
                    options=FFMPEG_OPTIONS,
                )
                self._started_at = time.monotonic()
                self.voice_client.play(source, after=_after_track)
                log.info("กำลังเล่นเพลง '%s' ใน guild %s", track.title, self.guild_id)
                await done_event.wait()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("เล่นเพลงไม่สำเร็จ: %s", track.title)
            finally:
                if (
                    not self._back_requested
                    and not self._stop_requested
                    and not self._seek_requested
                ):
                    self.history.append(track)
                    del self.history[:-50]
                self.current = None
                self._is_paused = False
                self._started_at = 0.0
                self._paused_at = None
