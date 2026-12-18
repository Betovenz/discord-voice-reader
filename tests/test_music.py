"""ทดสอบการแยกคีย์เวิร์ดเปิดเพลงและตัวจัดการคิวเพลง"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

from app.music import (
    MusicPlayer,
    Track,
    extract_music_query,
    format_timestamp,
    is_cancel_music_command,
    is_duration_command,
    parse_seek_seconds,
)


def test_extract_music_query_keywords() -> None:
    assert extract_music_query("เปิดเพลง AKB48") == "AKB48"
    assert extract_music_query("เปิดเพลง AKB48 ให้หน่อย") == "AKB48"
    assert extract_music_query("เปิดเพลง   https://www.youtube.com/watch?v=dQw4w9WgXcQ ให้หน่อยครับ") == (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    )
    assert extract_music_query("เปิดเพลง https://youtube.com/playlist?list=PL123 นะ") == (
        "https://youtube.com/playlist?list=PL123"
    )
    assert extract_music_query("เปิดเพลง") is None
    assert extract_music_query("สวัสดีครับ") is None


def test_music_player_pause_back_skip_stop() -> None:
    async def _run() -> None:
        vc = MagicMock()
        vc.is_connected.return_value = True
        vc.is_playing.return_value = True
        vc.is_paused.return_value = False

        player = MusicPlayer(
            guild_id=1,
            voice_client=vc,
            loop=asyncio.get_running_loop(),
        )
        t1 = Track(title="Song 1", webpage_url="https://youtu.be/1")
        t2 = Track(title="Song 2", webpage_url="https://youtu.be/2")
        player.history.append(t1)
        player.current = t2

        assert player.pause_or_resume() == "paused"
        vc.pause.assert_called_once()

        vc.is_playing.return_value = False
        vc.is_paused.return_value = True
        assert player.pause_or_resume() == "resumed"
        vc.resume.assert_called_once()

        vc.is_playing.return_value = True
        vc.is_paused.return_value = False
        assert player.back() is True
        assert list(player.queue) == [t1, t2]
        vc.stop.assert_called()

        assert player.skip() is True
        player.stop()
        assert len(player.queue) == 0
        assert player.current is None

    asyncio.run(_run())


def test_cancel_duration_and_seek_parsers() -> None:
    for msg in ("ยกเลิก", "ยกเลิกๆ", "ยกเลิกยกเลิก", "ยกเลิกนะ", "ยกเลิกได้เลย", "ยกเลิก ได้เลย"):
        assert is_cancel_music_command(msg) is True
    assert is_cancel_music_command("ยกเลิกนัดพรุ่งนี้") is False

    assert is_duration_command("ขอดูความยาวคลิป") is True
    assert is_duration_command("ขอดูความยาวคลิปหน่อย") is True
    assert is_duration_command("ความยาวเท่าไหร่") is False

    assert parse_seek_seconds("ข้ามไป 04.21") == 261
    assert parse_seek_seconds("ข้ามไป 04:21") == 261
    assert parse_seek_seconds("ข้ามไป 1:02:30") == 3750
    assert parse_seek_seconds("ข้ามไป 90") == 90
    assert parse_seek_seconds("ข้ามไป 04.99") is None
    assert parse_seek_seconds("ข้ามไปห้องอื่น") is None

    assert format_timestamp(261) == "04:21"
    assert format_timestamp(3750) == "1:02:30"
    assert format_timestamp(None) == "--:--"


def test_music_player_seek() -> None:
    async def _run() -> None:
        vc = MagicMock()
        vc.is_connected.return_value = True
        vc.is_playing.return_value = True
        vc.is_paused.return_value = False

        player = MusicPlayer(
            guild_id=1,
            voice_client=vc,
            loop=asyncio.get_running_loop(),
        )
        t1 = Track(title="Song 1", webpage_url="https://youtu.be/1", duration=300)
        player.current = t1

        assert player.seek(400) is False
        assert player.seek(261) is True
        assert player._pending_seek == 261
        assert list(player.queue) == [t1]
        vc.stop.assert_called_once()

    asyncio.run(_run())
