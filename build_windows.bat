@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title PDF Map Stitcher 0.1.16 - Windows build

set "LOG=%~dp0build_log.txt"
set "PY_CMD="

echo ============================================================
echo PDF Map Stitcher 0.1.16 - сборка Windows EXE
echo Папка проекта: %CD%
echo Журнал: %LOG%
echo ============================================================

if not exist "app.py" (
    echo ОШИБКА: не найден app.py.
    echo Распакуйте ВЕСЬ архив проекта и запускайте BAT из папки pdf_map_stitcher.
    goto fail_no_log
)
if not exist "stitcher_core.py" (
    echo ОШИБКА: не найден stitcher_core.py.
    echo Распакуйте ВЕСЬ архив проекта и запускайте BAT из папки pdf_map_stitcher.
    goto fail_no_log
)
if not exist "requirements.txt" (
    echo ОШИБКА: не найден requirements.txt.
    echo BAT нельзя запускать отдельно: рядом должны лежать app.py, stitcher_core.py и requirements.txt.
    goto fail_no_log
)

rem Сначала пробуем Python Launcher, но не требуем его наличия.
where py >nul 2>nul
if not errorlevel 1 (
    py -3 --version >nul 2>nul
    if not errorlevel 1 set "PY_CMD=py -3"
)

rem Если py отсутствует или не работает, используем обычную команду python.
if not defined PY_CMD (
    where python >nul 2>nul
    if not errorlevel 1 (
        python --version >nul 2>nul
        if not errorlevel 1 set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    echo ОШИБКА: не найдена рабочая команда py или python.
    echo Проверьте установку Python и PATH. См. раздел диагностики в README_RU.md.
    goto fail_no_log
)

echo Найден интерпретатор: %PY_CMD%
%PY_CMD% --version

if exist "%LOG%" del "%LOG%" >nul 2>nul
echo Проверка версии Python...
%PY_CMD% -c "import sys; print(sys.version); raise SystemExit(0 if sys.version_info >= (3,11) else 1)" > "%LOG%" 2>&1
if errorlevel 1 (
    echo ОШИБКА: требуется Python 3.11 или новее. Подробности:
    type "%LOG%"
    goto fail_no_log
)

echo Создание чистого виртуального окружения...
if exist ".venv" rmdir /s /q ".venv" >> "%LOG%" 2>&1
%PY_CMD% -m venv ".venv" >> "%LOG%" 2>&1
if errorlevel 1 goto fail

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto fail

echo Обновление pip...
python -m pip install --upgrade pip >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo Установка библиотек проекта...
python -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo Сборка PDFMapStitcher.exe...
python -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name PDFMapStitcher ^
  --collect-all fitz ^
  --collect-all pymupdf ^
  --collect-all cv2 ^
  app.py >> "%LOG%" 2>&1
if errorlevel 1 goto fail

if not exist "dist\PDFMapStitcher.exe" (
    echo ОШИБКА: PyInstaller завершился без EXE-файла.
    goto fail
)

echo.
echo ============================================================
echo СБОРКА ЗАВЕРШЕНА УСПЕШНО
echo EXE: %CD%\dist\PDFMapStitcher.exe
echo Журнал сборки: %LOG%
echo ============================================================
echo.
pause
exit /b 0

:fail
echo.
echo СБОРКА НЕ УДАЛАСЬ. Последние сообщения журнала:
echo ------------------------------------------------------------
if exist "%LOG%" type "%LOG%"
echo ------------------------------------------------------------
echo Полный журнал сохранён: %LOG%
echo Скопируйте его содержимое при обращении за помощью.
echo.
pause
exit /b 1

:fail_no_log
echo.
pause
exit /b 1
