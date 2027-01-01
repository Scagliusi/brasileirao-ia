"""Roda o pipeline completo (o mesmo do atualizar_resultados.cmd) a partir do painel.

Não muda nada no pipeline: só chama `python pipeline.py completo` num processo
separado, na pasta do projeto, e repassa o que ele imprime.
"""
from __future__ import annotations

import os
import subprocess
import sys

from src.config import RAIZ

SIMULACOES = 1000
SEED = 42


def comando(temporada: int, simulacoes: int = SIMULACOES, seed: int = SEED) -> list[str]:
    return [sys.executable, '-u', str(RAIZ / 'pipeline.py'), 'completo',
            '--temporada', str(int(temporada)), '--simulacoes', str(int(simulacoes)), '--seed', str(int(seed))]


def verificar_requisitos() -> list[str]:
    """O que falta para a atualização funcionar. Lista vazia quando está tudo certo."""
    faltando = []
    if not os.getenv('FOOTBALL_DATA_KEY'):
        faltando.append('Falta FOOTBALL_DATA_KEY no .env (chave da API football-data.org).')
    if not os.getenv('DATABASE_URL'):
        faltando.append('Falta DATABASE_URL no .env (endereço do PostgreSQL).')
    if not (RAIZ / 'src/data/brasileirao_historico.csv').exists():
        faltando.append('Falta o arquivo src/data/brasileirao_historico.csv.')
    return faltando


def rodar_pipeline(temporada: int, ao_imprimir=None) -> tuple[bool, str]:
    """Executa o pipeline e devolve (deu_certo, tudo_que_foi_impresso)."""
    ambiente = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'}
    linhas = []
    with subprocess.Popen(comando(temporada), cwd=RAIZ, env=ambiente, text=True, encoding='utf-8',
                          errors='replace', stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as processo:
        for linha in processo.stdout:
            linhas.append(linha)
            if ao_imprimir:
                ao_imprimir(''.join(linhas[-40:]))
    return processo.returncode == 0, ''.join(linhas)
