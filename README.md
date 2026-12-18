# Discord Voice Chat Reader Bot

Discord bot that reads text channel messages aloud in a Voice Channel in real time using the **Gemini Live API**, plus a companion two-column web dashboard for live chat, Q&A, voice/model selection, and speed control.

## Features

- **Real-Time Voice Reading (`/join`):** Joins a Discord voice channel and speaks incoming messages from the target text channel.
- **Member Greetings:** Greets members who join or move into the bot's voice channel.
- **Conversational Reply Mode (`/reply`):** Responds to chat messages in both text and voice when enabled.
- **Smart Message Queue:** Automatically queues concurrent messages so responses never overlap.
- **8 Gemini Live Voices (`/voice`):** `Aoede`, `Kore`, `Leda`, `Zephyr`, `Puck`, `Charon`, `Fenrir`, `Orus`.
- **Two Reading Modes (`/mode`):**
  - `verbatim` — Reads chat messages naturally word-for-word.
  - `companion` — Reads messages and adds brief friendly commentary.
- **Slash Commands:** `/join`, `/leave`, `/voice`, `/mode`, `/reply`, `/skip`, `/status`.

## Getting Started

1. Create a Discord bot in the [Discord Developer Portal](https://discord.com/developers/applications) and enable **MESSAGE CONTENT INTENT**.
2. Copy `.env.example` to `.env` and configure your Discord bot token and Gemini API key.
3. Install dependencies and start the bot:

```bash
pip install -r requirements.txt
python main.py
```
