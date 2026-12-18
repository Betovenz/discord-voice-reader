"""จุดเริ่มต้นสำหรับรันบอทอ่านแชทกลุ่ม Discord"""

from __future__ import annotations

import logging
import sys

from app.bot import create_bot
from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    missing = settings.validate()
    if missing:
        print(
            f"กรุณาตั้งค่าตัวแปรในไฟล์ .env ให้ครบก่อนรัน: {', '.join(missing)}",
            file=sys.stderr,
        )
        sys.exit(1)

    bot = create_bot()
    bot.run(settings.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
