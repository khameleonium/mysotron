@echo off
chcp 65001 >nul
title Mysotrot — AI Music Studio
cd /d "%~dp0"

echo.
echo  =====================================================
echo    Mysotrot — Локальная студия генерации музыки
echo  =====================================================
echo.

where uv >nul 2>&1
if errorlevel 1 (
    echo [!] Не найден пакетный менеджер uv.
    echo     Установите его командой в PowerShell:
    echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [*] Первичная установка зависимостей Python ^(uv sync^)...
    uv sync
    if errorlevel 1 (
        echo [!] Ошибка при установке зависимостей.
        pause
        exit /b 1
    )
)

:run_loop
uv run mysotrot run %*
if "%ERRORLEVEL%"=="42" (
    echo.
    echo [*] Перезапуск Mysotrot по запросу...
    timeout /t 1 /nobreak >nul
    goto run_loop
)
if not "%ERRORLEVEL%"=="0" (
    echo.
    echo [!] Mysotrot завершился с кодом %ERRORLEVEL%.
    pause
)
