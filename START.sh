#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
echo ""
echo " ====================================================="
echo "   Mysotrot — Локальная студия генерации музыки"
echo " ====================================================="
echo ""

if ! command -v uv >/dev/null 2>&1; then
  echo "[!] Не найден пакетный менеджер uv."
  echo "    Установите его одной командой: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[*] Первичная установка зависимостей Python (uv sync)..."
  uv sync
fi

while true; do
  set +e
  uv run mysotrot run "$@"
  code=$?
  set -e
  if [ "$code" -eq 42 ]; then
    echo ""
    echo "[*] Перезапуск Mysotrot по запросу..."
    sleep 1
    continue
  fi
  exit "$code"
done
