"""Discord Bot สำหรับอ่านแชทกลุ่มออกเสียงใน Voice Channel ด้วย Gemini Live"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

import discord
from discord import app_commands
from discord.ext import commands

from .audio import StreamingPCMAudioSource
from .chat_reply import ChatResponder, extract_question_query
from .config import (
    HEYGEN_VOICES,
    LIVE_MODELS,
    MODES,
    TONES,
    VOICES,
    build_system_prompt,
    is_fish_model,
    settings,
)
from .engine import FishAudioEngine, GeminiLiveEngine
from .music import (
    MusicPlayer,
    extract_music_query,
    format_timestamp,
    is_cancel_music_command,
    is_duration_command,
    parse_seek_seconds,
)
from .text_cleaner import clean_message_text
from .web_ui import start_web_ui

log = logging.getLogger(__name__)


@dataclass
class GuildReaderSession:
    """สถานะการอ่านแชทของแต่ละเซิร์ฟเวอร์ (Guild)"""

    guild_id: int
    text_channel_id: int
    voice_channel_id: int
    voice_client: discord.VoiceClient
    voice: str
    mode: str
    model: str
    loop: asyncio.AbstractEventLoop
    tone: str = "calm"
    speech_speed: float = 1.0
    chat_replies: bool = False
    current_text: str | None = None
    queue: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    engine: GeminiLiveEngine | FishAudioEngine | None = None
    worker_task: asyncio.Task | None = None
    current_source: StreamingPCMAudioSource | None = None
    _playback_done: asyncio.Event | None = None
    _intentional_stop: bool = False
    _reconnecting: bool = False
    music: MusicPlayer = field(init=False)

    def __post_init__(self) -> None:
        self.music = MusicPlayer(
            guild_id=self.guild_id,
            voice_client=self.voice_client,
            loop=self.loop,
        )

    def _create_engine(self) -> GeminiLiveEngine | FishAudioEngine:
        if is_fish_model(self.model):
            tone_tag = TONES.get(self.tone, {}).get("tag", "calm")
            return FishAudioEngine(
                api_key=settings.openrouter_api_key,
                model=self.model,
                voice=self.voice,
                tone_tag=tone_tag,
            )
        return GeminiLiveEngine(
            api_key=settings.google_api_key,
            model=self.model,
            system_prompt=build_system_prompt(self.mode, self.tone),
            voice=self.voice,
        )

    async def start(self) -> None:
        self.engine = self._create_engine()
        await self.engine.__aenter__()
        self.worker_task = asyncio.create_task(
            self._worker(), name=f"reader-worker-{self.guild_id}"
        )

    async def stop(self) -> None:
        self._intentional_stop = True
        await self.music.shutdown()
        if self.current_source is not None:
            self.current_source.stop()
            self.current_source = None
        if self.voice_client.is_playing():
            self.voice_client.stop()
        if self.worker_task is not None:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            self.worker_task = None
        if self.engine is not None:
            await self.engine.__aexit__(None, None, None)
            self.engine = None
        if self.voice_client.is_connected():
            await self.voice_client.disconnect(force=True)

    async def restart_engine(self) -> None:
        """รีสตาร์ต GeminiLiveEngine เมื่อเปลี่ยนเสียงหรือโหมด"""
        if self.current_source is not None:
            self.current_source.stop()
        if self.voice_client.is_playing():
            self.voice_client.stop()
        if self.engine is not None:
            await self.engine.__aexit__(None, None, None)
        self.engine = self._create_engine()
        await self.engine.__aenter__()

    def skip_current(self) -> bool:
        if self.music.is_active:
            return self.music.skip()
        if self.current_source is None:
            return False
        self.current_source.stop()
        if self.voice_client.is_playing():
            self.voice_client.stop()
        return True

    async def _worker(self) -> None:
        while True:
            text = await self.queue.get()
            self.current_text = text
            try:
                if not self.voice_client.is_connected() or self.engine is None:
                    continue
                if self.music.is_active:
                    log.debug("ข้ามการอ่านข้อความใน guild %s ระหว่างเล่นเพลง", self.guild_id)
                    continue
                log.info("เริ่มอ่านข้อความใน guild %s", self.guild_id)
                await self._speak_and_play(text)
                log.info("อ่านข้อความเสร็จใน guild %s", self.guild_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("เกิดข้อผิดพลาดระหว่างอ่านข้อความใน guild %s", self.guild_id)
            finally:
                self.current_text = None
                self.queue.task_done()

    async def _speak_and_play(self, text: str) -> None:
        assert self.engine is not None
        source = StreamingPCMAudioSource(speed=self.speech_speed)
        self.current_source = source
        done_event = asyncio.Event()
        self._playback_done = done_event

        def _after_play(err: Exception | None) -> None:
            if err:
                log.error("Discord voice playback error: %s", err)
            self.loop.call_soon_threadsafe(done_event.set)

        if self.voice_client.is_playing():
            self.voice_client.stop()
        self.voice_client.play(source, after=_after_play)

        audio_chunks = 0
        audio_bytes = 0
        try:
            async for event in self.engine.speak_text(text):
                if event.type == "audio" and event.audio:
                    audio_chunks += 1
                    audio_bytes += len(event.audio)
                    sample_rate = int(event.data.get("sample_rate", 24_000))
                    source.push_pcm_mono(event.audio, sample_rate=sample_rate)
                elif event.type == "error":
                    log.warning("Engine error: %s", event.data.get("message"))
                    break
        finally:
            source.mark_finished()
        log.info(
            "ส่งเสียงเข้า Discord guild %s: %d chunks (%d bytes)",
            self.guild_id,
            audio_chunks,
            audio_bytes,
        )

        await done_event.wait()
        self.current_source = None
        self._playback_done = None


class ReaderBot(commands.Bot):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True
        super().__init__(command_prefix="!", intents=intents)
        self.sessions: dict[int, GuildReaderSession] = {}
        self.web_runner = None
        self.chat_responder = ChatResponder()

    async def setup_hook(self) -> None:
        await self.tree.sync()
        log.info("ซิงก์ Slash Commands กับ Discord เรียบร้อย")
        self.web_runner = await start_web_ui(self)
        log.info("หน้าเว็บส่งข้อความพร้อมใช้งานที่ http://127.0.0.1:%s", settings.web_ui_port)

    async def close(self) -> None:
        for guild_id in list(self.sessions):
            session = self.sessions.pop(guild_id, None)
            if session is not None:
                await session.stop()
        if self.web_runner is not None:
            await self.web_runner.cleanup()
            self.web_runner = None
        await self.chat_responder.close()
        await super().close()

    async def on_ready(self) -> None:
        log.info("บอทออนไลน์แล้วในชื่อ %s (ID: %s)", self.user, self.user.id if self.user else "-")

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return

        session = self.sessions.get(message.guild.id)
        if session is None or message.channel.id != session.text_channel_id:
            return

        # ข้ามข้อความคำสั่ง prefix
        if message.content.startswith("!"):
            return

        # คีย์เวิร์ดเปิดเพลง: ไม่ต้องอ่านข้อความนี้ด้วย TTS แต่ส่งเข้าเครื่องเล่นเพลงแทน
        music_query = extract_music_query(message.content)
        if music_query is not None:
            asyncio.create_task(
                self._play_music_from_message(session, message, music_query),
                name=f"music-msg-{message.id}",
            )
            return

        # คีย์เวิร์ดยกเลิก/ปิดเพลง
        if is_cancel_music_command(message.content):
            if session.music.is_active:
                session.music.stop()
                await message.reply("⏹️ ปิดเพลงและล้างคิวเพลงแล้ว", mention_author=False)
            else:
                await message.reply("ตอนนี้ไม่มีเพลงที่กำลังเล่นอยู่", mention_author=False)
            return

        # คีย์เวิร์ดขอดูความยาวคลิป
        if is_duration_command(message.content):
            track = session.music.current
            if track is None:
                await message.reply("ตอนนี้ไม่มีเพลงหรือคลิปที่กำลังเล่นอยู่", mention_author=False)
            else:
                elapsed = format_timestamp(session.music.elapsed_seconds())
                total = format_timestamp(track.duration)
                await message.reply(
                    f"⏱️ **{track.title}** — `{elapsed} / {total}`",
                    mention_author=False,
                )
            return

        # คีย์เวิร์ดกรอคลิป: ข้ามไป <เวลา> เช่น ข้ามไป 04.21
        seek_seconds = parse_seek_seconds(message.content)
        if seek_seconds is not None:
            track = session.music.current
            if track is None:
                await message.reply("ตอนนี้ไม่มีเพลงหรือคลิปที่กำลังเล่นอยู่", mention_author=False)
            elif session.music.seek(seek_seconds):
                await message.reply(
                    f"⏩ ข้ามไปที่ `{format_timestamp(seek_seconds)}` แล้ว (**{track.title}**)",
                    mention_author=False,
                )
            else:
                total = format_timestamp(track.duration)
                await message.reply(
                    f"ไม่สามารถข้ามไปที่ `{format_timestamp(seek_seconds)}` ได้ (ความยาวคลิป `{total}`)",
                    mention_author=False,
                )
            return

        # คีย์เวิร์ดถามคำถาม: ตอบลงแชทและอ่านคำตอบออกเสียงโดยไม่อ่านข้อความคำสั่งซ้ำ
        question_query = extract_question_query(message.content)
        if question_query is not None:
            asyncio.create_task(
                self._reply_in_channel(session, message, question_query[:1500]),
                name=f"chat-reply-{message.id}",
            )
            return

        cleaned = clean_message_text(
            message.clean_content,
            author_name=message.author.display_name,
            attachment_count=len(message.attachments),
            read_author=settings.read_author_name,
        )
        if cleaned:
            await session.queue.put(cleaned)

        # โหมดสนทนาจะตอบทุกข้อความจากสมาชิกในห้องแชทที่เลือก
        if session.chat_replies and message.clean_content.strip():
            asyncio.create_task(
                self._reply_in_channel(session, message, message.clean_content[:1500]),
                name=f"chat-reply-{message.id}",
            )

    async def _reply_in_channel(
        self, session: GuildReaderSession, message: discord.Message, prompt: str
    ) -> None:
        try:
            answer = await self.chat_responder.reply(
                message.guild.id,
                message.author.display_name,
                prompt[:1500],
            )
            if answer and self.sessions.get(session.guild_id) is session:
                await message.reply(answer[:1900], mention_author=False)
                await session.queue.put(answer)
        except Exception:
            log.exception("สร้างคำตอบแชทไม่สำเร็จใน guild %s", session.guild_id)

    async def _play_music_from_message(
        self, session: GuildReaderSession, message: discord.Message, query: str
    ) -> None:
        try:
            tracks = await session.music.enqueue(
                query, requested_by=message.author.display_name
            )
            if not tracks:
                await message.reply("ไม่พบเพลงหรือเพลย์ลิสต์ที่ค้นหา", mention_author=False)
                return
            if len(tracks) == 1:
                await message.reply(
                    f"🎵 เพิ่มเข้าคิวเพลง: **{tracks[0].title}**",
                    mention_author=False,
                )
            else:
                await message.reply(
                    f"📃 เพิ่มเพลย์ลิสต์ **{len(tracks)}** เพลงเข้าคิวแล้ว (เพลงแรก: **{tracks[0].title}**)",
                    mention_author=False,
                )
        except Exception as exc:
            log.exception("เปิดเพลงจากแชทไม่สำเร็จใน guild %s", session.guild_id)
            await message.reply(f"เปิดเพลงไม่สำเร็จ: {exc}", mention_author=False)

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        if self.user is None:
            return

        if member.id == self.user.id:
            session = self.sessions.get(member.guild.id)
            if session is None:
                return
            if after.channel is not None:
                session.voice_channel_id = after.channel.id
                return
            # ถ้าหลุดออกจากห้องเสียงโดยไม่ได้สั่ง /leave ให้พยายามต่อกลับเข้าห้องเดิมอัตโนมัติ
            if before.channel is not None and not session._intentional_stop and not session._reconnecting:
                asyncio.create_task(
                    self._reconnect_voice(session),
                    name=f"voice-reconnect-{member.guild.id}",
                )
            return

        if member.bot or after.channel is None:
            return

        # ทักสมาชิกที่เพิ่งเข้าหรือย้ายเข้าห้องเสียงที่บอทกำลังอ่านอยู่
        if before.channel is None or before.channel.id != after.channel.id:
            session = self.sessions.get(member.guild.id)
            if (
                session is not None
                and session.voice_client.channel is not None
                and session.voice_client.channel.id == after.channel.id
            ):
                await session.queue.put(f"สวัสดีคุณ {member.display_name} เข้าห้องเสียงแล้ว")

    async def _reconnect_voice(self, session: GuildReaderSession) -> None:
        session._reconnecting = True
        try:
            await asyncio.sleep(1.5)
            for attempt in range(5):
                if (
                    session._intentional_stop
                    or self.sessions.get(session.guild_id) is not session
                    or self.is_closed()
                ):
                    return
                if session.voice_client.is_connected():
                    log.info("บอทเชื่อมต่อห้องเสียงเดิมใน guild %s แล้ว", session.guild_id)
                    return
                try:
                    channel = self.get_channel(session.voice_channel_id)
                    if channel is None:
                        channel = await self.fetch_channel(session.voice_channel_id)
                    if not isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
                        break
                    try:
                        await session.voice_client.disconnect(force=True)
                    except Exception:
                        pass
                    new_vc = await channel.connect(reconnect=True)
                    session.voice_client = new_vc
                    session.music.voice_client = new_vc
                    log.info(
                        "ต่อกลับเข้าห้องเสียง %s (guild %s) สำเร็จ",
                        channel.name,
                        session.guild_id,
                    )
                    return
                except Exception:
                    log.warning(
                        "ต่อกลับเข้าห้องเสียงใน guild %s ไม่สำเร็จ (ครั้งที่ %d/5)",
                        session.guild_id,
                        attempt + 1,
                        exc_info=True,
                    )
                    await asyncio.sleep(2.0 * (attempt + 1))

            if self.sessions.get(session.guild_id) is session and not session._intentional_stop:
                self.sessions.pop(session.guild_id, None)
                await session.stop()
                log.info("ปิด session ของ guild %s หลังต่อกลับเข้าห้องเสียงไม่สำเร็จ", session.guild_id)
        finally:
            session._reconnecting = False


def create_bot() -> ReaderBot:
    bot = ReaderBot()

    @bot.tree.command(name="join", description="ให้บอทเข้าห้องเสียงของคุณและเริ่มอ่านแชทในห้องนี้")
    @app_commands.describe(channel="ห้องแชทที่ต้องการให้อ่าน (ไม่ระบุ = ห้องที่พิมพ์คำสั่ง)")
    async def join_cmd(
        interaction: discord.Interaction,
        channel: discord.TextChannel | None = None,
    ) -> None:
        if interaction.guild is None or not isinstance(interaction.user, discord.Member):
            await interaction.response.send_message("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์", ephemeral=True)
            return

        voice_state = interaction.user.voice
        if voice_state is None or voice_state.channel is None:
            await interaction.response.send_message(
                "กรุณาเข้าห้องเสียง (Voice Channel) ก่อนเรียก `/join` ", ephemeral=True
            )
            return

        target_text_channel = channel or interaction.channel
        if target_text_channel is None:
            await interaction.response.send_message("ไม่พบห้องแชทเป้าหมาย", ephemeral=True)
            return

        await interaction.response.defer()

        old_session = bot.sessions.pop(interaction.guild.id, None)
        if old_session is not None:
            await old_session.stop()

        vc = await voice_state.channel.connect()
        session = GuildReaderSession(
            guild_id=interaction.guild.id,
            text_channel_id=target_text_channel.id,
            voice_channel_id=voice_state.channel.id,
            voice_client=vc,
            voice=settings.default_voice,
            mode=settings.default_mode if settings.default_mode in MODES else "verbatim",
            tone=settings.default_tone if settings.default_tone in TONES else "calm",
            model=settings.gemini_model,
            loop=asyncio.get_running_loop(),
        )
        try:
            await session.start()
        except Exception as exc:
            await vc.disconnect(force=True)
            await interaction.followup.send(f"เชื่อมต่อ Gemini Live ไม่สำเร็จ: {exc}")
            return

        bot.sessions[interaction.guild.id] = session
        await interaction.followup.send(
            f"เข้าห้องเสียง **{voice_state.channel.name}** แล้ว! "
            f"กำลังอ่านแชทจาก <#{target_text_channel.id}> "
            f"(เสียง: `{session.voice}`, โหมด: `{session.mode}`)"
        )

    @bot.tree.command(name="leave", description="ให้บอทออกจากห้องเสียงและหยุดอ่านแชท")
    async def leave_cmd(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            await interaction.response.send_message("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์", ephemeral=True)
            return

        session = bot.sessions.pop(interaction.guild.id, None)
        if session is None:
            await interaction.response.send_message("ตอนนี้บอทไม่ได้อยู่ในห้องเสียง", ephemeral=True)
            return

        await interaction.response.defer()
        await session.stop()
        await interaction.followup.send("ออกจากห้องเสียงและหยุดอ่านแชทแล้ว")

    def _allowed_voices_for_model(model: str) -> list[str]:
        if model.startswith("heygen/"):
            return HEYGEN_VOICES
        if model.startswith("fish-audio/"):
            return ["default"]
        return VOICES

    @bot.tree.command(name="voice", description="เปลี่ยนเสียงพูดของบอทตามโมเดลที่ใช้อยู่")
    @app_commands.describe(name="เลือกชื่อเสียงพูดของโมเดลปัจจุบัน")
    async def voice_cmd(interaction: discord.Interaction, name: str) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("กรุณาเรียก `/join` ก่อนเปลี่ยนเสียง", ephemeral=True)
            return

        allowed = _allowed_voices_for_model(session.model)
        if name not in allowed:
            await interaction.response.send_message(
                f"โมเดล `{session.model}` รองรับเฉพาะเสียง: {', '.join(allowed)}",
                ephemeral=True,
            )
            return

        await interaction.response.defer()
        session.voice = name
        await session.restart_engine()
        await interaction.followup.send(f"เปลี่ยนเสียงพูดเป็น `{session.voice}` แล้ว")

    @voice_cmd.autocomplete("name")
    async def voice_autocomplete(
        interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        session = bot.sessions.get(interaction.guild_id) if interaction.guild_id else None
        model = session.model if session else settings.gemini_model
        choices = _allowed_voices_for_model(model)
        needle = current.strip().lower()
        return [
            app_commands.Choice(name=v, value=v)
            for v in choices
            if not needle or needle in v.lower()
        ][:25]

    @bot.tree.command(name="mode", description="เปลี่ยนโหมดการอ่านแชท")
    @app_commands.choices(
        mode=[
            app_commands.Choice(name="อ่านตามข้อความ (verbatim)", value="verbatim"),
            app_commands.Choice(name="เพื่อนช่วยคุย/แซวสั้นๆ (companion)", value="companion"),
        ]
    )
    async def mode_cmd(interaction: discord.Interaction, mode: app_commands.Choice[str]) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("กรุณาเรียก `/join` ก่อนเปลี่ยนโหมด", ephemeral=True)
            return

        await interaction.response.defer()
        session.mode = mode.value
        await session.restart_engine()
        await interaction.followup.send(f"เปลี่ยนโหมดการอ่านเป็น `{session.mode}` แล้ว")

    @bot.tree.command(name="tone", description="เปลี่ยนอารมณ์และน้ำเสียงในการพูดของบอท")
    @app_commands.choices(
        tone=[app_commands.Choice(name=info["label"], value=key) for key, info in TONES.items()]
    )
    async def tone_cmd(interaction: discord.Interaction, tone: app_commands.Choice[str]) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("กรุณาเรียก `/join` ก่อนเปลี่ยนอารมณ์", ephemeral=True)
            return

        await interaction.response.defer()
        session.tone = tone.value
        await session.restart_engine()
        await interaction.followup.send(f"เปลี่ยนอารมณ์การพูดเป็น `{tone.name}` แล้ว")

    @bot.tree.command(name="skip", description="ข้ามข้อความที่กำลังอ่านอยู่")
    async def skip_cmd(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None or not session.skip_current():
            await interaction.response.send_message("ไม่มีข้อความที่กำลังอ่านอยู่", ephemeral=True)
            return
        await interaction.response.send_message("ข้ามข้อความปัจจุบันแล้ว")

    @bot.tree.command(name="status", description="ดูสถานะการทำงานของบอทอ่านแชท")
    async def status_cmd(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("บอทยังไม่ได้เริ่มอ่านแชทในเซิร์ฟเวอร์นี้", ephemeral=True)
            return

        vc_name = session.voice_client.channel.name if session.voice_client.channel else "-"
        await interaction.response.send_message(
            f"**สถานะบอทอ่านแชท**\n"
            f"- ห้องเสียง: **{vc_name}**\n"
            f"- ห้องแชทที่อ่าน: <#{session.text_channel_id}>\n"
            f"- เสียง: `{session.voice}`\n"
            f"- โมเดล: `{session.model}`\n"
            f"- ความเร็ว: `{session.speech_speed:.2f}×`\n"
            f"- โหมด: `{session.mode}`\n"
            f"- อารมณ์: `{TONES.get(session.tone, {}).get('label', session.tone)}`\n"
            f"- โหมดสนทนาในแชท: `{ 'เปิด' if session.chat_replies else 'ปิด' }`\n"
            f"- สถานะเสียง: `{ 'กำลังประมวลผล' if session.current_text is not None else 'ว่าง' }`\n"
            f"- คิวรออ่าน: `{session.queue.qsize()}` ข้อความ"
        )

    @bot.tree.command(name="reply", description="เปิดหรือปิดโหมดสนทนาตอบทุกข้อความในห้องแชทที่เลือก")
    @app_commands.describe(enabled="เปิดหรือปิดโหมดตอบแชท")
    async def reply_cmd(interaction: discord.Interaction, enabled: bool) -> None:
        if interaction.guild is None:
            await interaction.response.send_message("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์", ephemeral=True)
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("กรุณาเรียก `/join` ก่อนเปิดโหมดตอบแชท", ephemeral=True)
            return
        session.chat_replies = enabled
        state = "เปิด" if enabled else "ปิด"
        await interaction.response.send_message(
            f"{state}โหมดสนทนาแล้ว บอทจะตอบข้อความในห้องแชทที่เลือกทั้งในแชทและห้องเสียง"
        )

    @bot.tree.command(name="play", description="ค้นหาและเปิดเพลงหรือเพลย์ลิสต์จาก YouTube")
    @app_commands.describe(query="ชื่อเพลง ลิงก์ YouTube หรือลิงก์ Playlist")
    async def play_cmd(interaction: discord.Interaction, query: str) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("กรุณาเรียก `/join` ก่อนเปิดเพลง", ephemeral=True)
            return
        await interaction.response.defer()
        try:
            tracks = await session.music.enqueue(
                query, requested_by=interaction.user.display_name
            )
            if not tracks:
                await interaction.followup.send("ไม่พบเพลงหรือเพลย์ลิสต์ที่ค้นหา")
                return
            if len(tracks) == 1:
                await interaction.followup.send(f"🎵 เพิ่มเข้าคิวเพลง: **{tracks[0].title}**")
            else:
                await interaction.followup.send(
                    f"📃 เพิ่มเพลย์ลิสต์ **{len(tracks)}** เพลงเข้าคิวแล้ว (เพลงแรก: **{tracks[0].title}**)"
                )
        except Exception as exc:
            await interaction.followup.send(f"เปิดเพลงไม่สำเร็จ: {exc}")

    @bot.tree.command(name="pause", description="หยุดเพลงชั่วคราว หรือเล่นต่อ")
    async def pause_cmd(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("กรุณาเรียก `/join` ก่อน", ephemeral=True)
            return
        state = session.music.pause_or_resume()
        if state == "paused":
            await interaction.response.send_message("⏸️ หยุดเพลงชั่วคราวแล้ว")
        elif state == "resumed":
            await interaction.response.send_message("▶️ เล่นเพลงต่อแล้ว")
        else:
            await interaction.response.send_message("ไม่มีเพลงที่กำลังเล่นอยู่", ephemeral=True)

    @bot.tree.command(name="stop", description="หยุดเล่นเพลงและล้างคิวเพลงทั้งหมด")
    async def stop_cmd(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("กรุณาเรียก `/join` ก่อน", ephemeral=True)
            return
        session.music.stop()
        await interaction.response.send_message("⏹️ หยุดเล่นเพลงและล้างคิวเพลงแล้ว")

    @bot.tree.command(name="back", description="ย้อนกลับไปเล่นเพลงก่อนหน้า")
    async def back_cmd(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            return
        session = bot.sessions.get(interaction.guild.id)
        if session is None or not session.music.back():
            await interaction.response.send_message("ไม่มีเพลงก่อนหน้าให้ย้อนกลับ", ephemeral=True)
            return
        await interaction.response.send_message("⏮️ ย้อนกลับไปเล่นเพลงก่อนหน้าแล้ว")

    return bot
