"""แปลงเสียง PCM16 mono 24 kHz จาก Gemini Live เป็น PCM16 stereo 48 kHz สำหรับ Discord"""

from __future__ import annotations

import threading
import time

import discord
import numpy as np

from .config import DISCORD_FRAME_BYTES


def pcm_mono_to_48k_stereo(
    pcm: bytes, *, source_rate: int = 24_000, speed: float = 1.0
) -> bytes:
    """แปลงเสียง PCM16 mono จาก sample_rate ต้นทางเป็น PCM16 stereo 48 kHz"""
    usable = len(pcm) - (len(pcm) % 2)
    if usable < 2:
        return b""

    samples = np.frombuffer(pcm[:usable], dtype=np.int16)
    speed = max(1.0, min(1.75, float(speed)))
    step = (source_rate * speed) / 48_000.0
    output_length = max(1, int(round(len(samples) / step)))
    positions = np.minimum(np.arange(output_length, dtype=np.float64) * step, len(samples) - 1)
    left = positions.astype(np.intp)
    right = np.minimum(left + 1, len(samples) - 1)
    fraction = positions - left
    interpolated = (
        samples[left].astype(np.float64) * (1 - fraction)
        + samples[right].astype(np.float64) * fraction
    )
    upsampled = np.rint(interpolated).clip(-32768, 32767).astype(np.int16)

    stereo = np.repeat(upsampled[:, None], 2, axis=1).reshape(-1)
    return stereo.tobytes()


def pcm24k_mono_to_48k_stereo(pcm: bytes, speed: float = 1.0) -> bytes:
    """แปลงเสียง PCM16 mono 24 kHz เป็น PCM16 stereo 48 kHz"""
    return pcm_mono_to_48k_stereo(pcm, source_rate=24_000, speed=speed)


class StreamingPCMAudioSource(discord.AudioSource):
    """AudioSource แบบสตรีมที่รับก้อน PCM จาก async loop แล้วส่งให้ Discord thread ทีละ 20 ms"""

    def __init__(self, *, speed: float = 1.0) -> None:
        self._lock = threading.Condition()
        self._buffer = bytearray()
        self._finished = False
        self._stopped = False
        self._speed = max(1.0, min(1.75, float(speed)))

    def push_pcm_mono(self, pcm: bytes, *, sample_rate: int = 24_000) -> None:
        """รับเสียง mono จากเครื่องยนต์เสียงแล้วแปลงเก็บเข้าบัฟเฟอร์ 48 kHz stereo"""
        converted = pcm_mono_to_48k_stereo(
            pcm, source_rate=sample_rate, speed=self._speed
        )
        if not converted:
            return
        with self._lock:
            if not self._stopped:
                self._buffer.extend(converted)
                self._lock.notify_all()

    def push_pcm24k_mono(self, pcm: bytes) -> None:
        """รับเสียง 24 kHz mono จาก Gemini Live แล้วแปลงเก็บเข้าบัฟเฟอร์"""
        self.push_pcm_mono(pcm, sample_rate=24_000)

    def mark_finished(self) -> None:
        """แจ้งว่าจบการพูดของข้อความนี้แล้ว"""
        with self._lock:
            self._finished = True
            self._lock.notify_all()

    def stop(self) -> None:
        """หยุดและล้างคิวทันที (ใช้เมื่อ /skip หรือ /leave)"""
        with self._lock:
            self._stopped = True
            self._finished = True
            self._buffer.clear()
            self._lock.notify_all()

    def read(self) -> bytes:
        """ถูกเรียกจากเธรดเล่นเสียงของ Discord ทุก 20 ms"""
        deadline = time.monotonic() + 0.015
        with self._lock:
            while (
                not self._stopped
                and not self._finished
                and len(self._buffer) < DISCORD_FRAME_BYTES
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._lock.wait(timeout=remaining)

            if self._stopped:
                return b""

            if len(self._buffer) >= DISCORD_FRAME_BYTES:
                frame = bytes(self._buffer[:DISCORD_FRAME_BYTES])
                del self._buffer[:DISCORD_FRAME_BYTES]
                return frame

            if self._finished:
                if len(self._buffer) > 0:
                    frame = bytes(self._buffer) + b"\x00" * (
                        DISCORD_FRAME_BYTES - len(self._buffer)
                    )
                    self._buffer.clear()
                    return frame
                return b""

            # ยังไม่จบตาพูดแต่ก้อนถัดไปยังไม่มา ส่งความเงียบชั่วคราวกันสายตัด
            return b"\x00" * DISCORD_FRAME_BYTES

    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        self.stop()
