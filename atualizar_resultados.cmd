@echo off
setlocal
cd /d "%~dp0"

rem Procura o Python do ambiente virtual do projeto (.venv ou venv).
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"

if not defined PY (
  echo Ambiente virtual nao encontrado. Vou criar o .venv e instalar as dependencias.
  echo Isso so acontece na primeira vez e pode levar alguns minutos.
  where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
  if not exist ".venv\Scripts\python.exe" (
    echo Nao consegui criar o .venv. Confira se o Python esta instalado: python --version
    pause
    exit /b 1
  )
  set "PY=.venv\Scripts\python.exe"
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo A instalacao das dependencias falhou. Veja a mensagem acima.
    pause
    exit /b 1
  )
)

if not exist ".env" (
  echo Arquivo .env nao encontrado. Copie o .env.example para .env e preencha as chaves.
  pause
  exit /b 1
)

echo Atualizando dados, treinando, simulando e publicando no PostgreSQL...
"%PY%" -u pipeline.py completo --temporada 2026 --simulacoes 1000 --seed 42
if errorlevel 1 (
  echo.
  echo A atualizacao parou. Leia a mensagem acima. Os resultados antigos continuam no banco.
) else (
  echo.
  echo Pronto. No painel, clique em "Recarregar resultados".
)
pause
