"""Конвейер распознавания источников света по сессиям захвата (см. PLAN.md)."""
import sys

# В консоли Windows вывод может быть в cp1251, где нет «×», «≈» и т. п. — переводим в UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() not in ("utf-8", "utf8"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
