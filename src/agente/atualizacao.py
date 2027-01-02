"""Roda etapas do pipeline a partir do painel, sem mudar nada no pipeline.

Duas ações separadas:
- historico: busca os jogos na API, trata e calcula features e estados (`pipeline.py atualizar`).
- previsao: treina, simula a temporada e publica no banco (`treinar`, `simular`, `salvar`).
- pre_temporada: prevê uma temporada que ainda não começou, a partir do fim da anterior
  (`pre-temporada`, `treinar`, `simular`, `salvar`).
`completo` faz as duas, igual ao atualizar_resultados.cmd.
"""
from __future__ import annotations

import os
import subprocess
import sys

from src.config import ARTEFATOS, RAIZ

SIMULACOES = 1000
SEED = 42
ACOES = {
    'historico': ['atualizar'],
    'previsao': ['treinar', 'simular', 'salvar'],
    'completo': ['completo'],
    'pre_temporada': ['pre-temporada', 'treinar', 'simular', 'salvar'],
}
NOMES = {'historico': 'Atualizar dados históricos', 'previsao': 'Gerar nova previsão',
         'completo': 'Atualizar tudo', 'pre_temporada': 'Prever temporada que não começou'}


def comando(temporada: int, etapa: str = 'completo', simulacoes: int = SIMULACOES, seed: int = SEED) -> list[str]:
    return [sys.executable, '-u', str(RAIZ / 'pipeline.py'), etapa,
            '--temporada', str(int(temporada)), '--simulacoes', str(int(simulacoes)), '--seed', str(int(seed))]


def verificar_requisitos(acao: str = 'completo') -> list[str]:
    """O que falta para a ação funcionar. Lista vazia quando está tudo certo."""
    faltando = []
    if acao in ('historico', 'completo', 'pre_temporada'):
        if not os.getenv('FOOTBALL_DATA_KEY'):
            faltando.append('Falta FOOTBALL_DATA_KEY no .env (chave da API football-data.org).')
        if not (RAIZ / 'src/data/brasileirao_historico.csv').exists():
            faltando.append('Falta o arquivo src/data/brasileirao_historico.csv.')
    if acao == 'previsao' and not (ARTEFATOS / 'dados.joblib').exists():
        faltando.append('Ainda não há dados históricos processados. Atualize os dados históricos primeiro.')
    if not os.getenv('DATABASE_URL'):
        faltando.append('Falta DATABASE_URL no .env (endereço do PostgreSQL).')
    return faltando


def rodar_pipeline(temporada: int, ao_imprimir=None, acao: str = 'completo') -> tuple[bool, str]:
    """Executa as etapas da ação em ordem e para na primeira que falhar. Devolve (deu_certo, saída)."""
    ambiente = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'}
    linhas = []
    for etapa in ACOES[acao]:
        linhas.append(f'$ pipeline.py {etapa}\n')
        with subprocess.Popen(comando(temporada, etapa), cwd=RAIZ, env=ambiente, text=True, encoding='utf-8',
                              errors='replace', stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as processo:
            for linha in processo.stdout:
                linhas.append(linha)
                if ao_imprimir:
                    ao_imprimir(''.join(linhas[-40:]))
        if processo.returncode != 0:
            return False, ''.join(linhas)
    return True, ''.join(linhas)
