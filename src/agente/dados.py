"""Consultas somente de leitura sobre uma execução publicada.

Tudo aqui usa as tabelas que o pipeline já gravou no PostgreSQL. Nada treina,
simula ou altera o modelo: o agente só lê o que o pipeline publicou.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

METRICAS = {
    'titulo': ('prob_titulo', 'título'),
    'g4': ('prob_g4', 'G4'),
    'g6': ('prob_g6', 'G6'),
    'z4': ('prob_z4', 'Z4 (rebaixamento)'),
}


def normalizar(texto: str) -> str:
    """Minúsculas, sem acento e sem pontuação: 'São Paulo' -> 'sao paulo'."""
    texto = unicodedata.normalize('NFKD', str(texto)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9 ]+', ' ', texto.lower()).strip()


def _r(valor, casas=1):
    return None if pd.isna(valor) else round(float(valor), casas)


@dataclass
class DadosBrasileirao:
    """Tabelas de uma execução, já sem as colunas internas de id."""
    classificacao: pd.DataFrame
    resumo: pd.DataFrame
    posicoes: pd.DataFrame
    jogos: pd.DataFrame
    meta: dict = field(default_factory=dict)

    # ---------- nomes de times ----------
    @property
    def times(self) -> list[str]:
        return sorted(self.classificacao['time'].tolist())

    def encontrar_time(self, nome: str) -> str | None:
        """Aceita nome parcial ou sem acento ('sao paulo', 'fla')."""
        alvo = normalizar(nome)
        if not alvo:
            return None
        mapa = {normalizar(t): t for t in self.times}
        if alvo in mapa:
            return mapa[alvo]
        parciais = [t for n, t in mapa.items() if n.startswith(alvo) or alvo in n.split()]
        if len(parciais) == 1:
            return parciais[0]
        parecidos = difflib.get_close_matches(alvo, list(mapa), n=1, cutoff=0.75)
        return mapa[parecidos[0]] if parecidos else None

    def times_no_texto(self, texto: str) -> list[str]:
        """Times citados numa frase, na ordem em que aparecem."""
        frase = f' {normalizar(texto)} '
        achados = []
        for t in self.times:
            pos = frase.find(f' {normalizar(t)} ')
            if pos >= 0:
                achados.append((pos, t))
        return [t for _, t in sorted(achados)]

    def _exigir_time(self, nome: str) -> str:
        time = self.encontrar_time(nome)
        if time is None:
            raise ValueError(f'Time "{nome}" não encontrado. Times disponíveis: {", ".join(self.times)}.')
        return time

    # ---------- consultas ----------
    def contexto(self) -> dict:
        return {
            'temporada': self.meta.get('temporada'),
            'ultima_partida_na_base': self.meta.get('ultima_partida'),
            'temporadas_simuladas': self.meta.get('num_simulacoes'),
            'jogos_restantes': int(len(self.jogos)),
            'avisos': self.meta.get('avisos') or [],
            'times': self.times,
        }

    def tabela(self, limite: int = 20) -> list[dict]:
        tab = self.classificacao.sort_values('posicao').head(max(1, int(limite)))
        colunas = ['posicao', 'time', 'pontos', 'jogos', 'vitorias', 'saldo_gols', 'gols_pro', 'gols_contra']
        return [{k: (int(v) if isinstance(v, (int, float)) and not pd.isna(v) else v)
                 for k, v in linha.items()} for linha in tab[colunas].to_dict('records')]

    def resumo_time(self, nome: str) -> dict:
        time = self._exigir_time(nome)
        real = self.classificacao.loc[self.classificacao['time'].eq(time)].iloc[0]
        r = self.resumo.loc[self.resumo['time'].eq(time)].iloc[0]
        dist = self.posicoes.loc[self.posicoes['time'].eq(time)].sort_values('probabilidade', ascending=False)
        return {
            'time': time,
            'posicao_atual': int(real['posicao']), 'pontos': int(real['pontos']), 'jogos': int(real['jogos']),
            'chance_titulo_pct': _r(r['prob_titulo']), 'chance_g4_pct': _r(r['prob_g4']),
            'chance_g6_pct': _r(r['prob_g6']), 'chance_z4_pct': _r(r['prob_z4']),
            'posicao_media_simulada': _r(r['posicao_media']),
            'posicoes_mais_provaveis': [{'posicao': int(p), 'chance_pct': _r(c)}
                                        for p, c in dist[['posicao', 'probabilidade']].head(3).itertuples(index=False)],
        }

    def prever_jogo(self, time_a: str, time_b: str) -> dict:
        a, b = self._exigir_time(time_a), self._exigir_time(time_b)
        if a == b:
            raise ValueError('Escolha dois times diferentes.')
        j = self.jogos
        linha = j.loc[(j['mandante'].eq(a) & j['visitante'].eq(b)) | (j['mandante'].eq(b) & j['visitante'].eq(a))]
        if linha.empty:
            return {'encontrado': False, 'time_a': a, 'time_b': b,
                    'motivo': 'Esse confronto não está entre os jogos restantes publicados (pode já ter acontecido).'}
        jogo = linha.sort_values(['rodada', 'data_jogo']).iloc[0]
        return {
            'encontrado': True, 'rodada': None if pd.isna(jogo['rodada']) else int(jogo['rodada']),
            'data': None if pd.isna(jogo['data_jogo']) else str(pd.Timestamp(jogo['data_jogo']).date()),
            'mandante': jogo['mandante'], 'visitante': jogo['visitante'],
            'vitoria_mandante_pct': _r(jogo['prob_h']), 'empate_pct': _r(jogo['prob_d']),
            'vitoria_visitante_pct': _r(jogo['prob_a']),
            'odd_justa_mandante': _r(jogo.get('odd_justa_h'), 2), 'odd_justa_empate': _r(jogo.get('odd_justa_d'), 2),
            'odd_justa_visitante': _r(jogo.get('odd_justa_a'), 2),
        }

    def jogos_do_time(self, nome: str, limite: int = 5) -> list[dict]:
        time = self._exigir_time(nome)
        j = self.jogos.loc[self.jogos['mandante'].eq(time) | self.jogos['visitante'].eq(time)]
        j = j.sort_values(['rodada', 'data_jogo']).head(max(1, int(limite)))
        return [self.prever_jogo(m, v) for m, v in j[['mandante', 'visitante']].itertuples(index=False)]

    def ranking(self, metrica: str = 'titulo', limite: int = 5) -> list[dict]:
        chave = normalizar(metrica).replace(' ', '')
        if chave not in METRICAS:
            raise ValueError(f'Métrica inválida. Use: {", ".join(METRICAS)}.')
        coluna, nome = METRICAS[chave]
        top = self.resumo.sort_values(coluna, ascending=False).head(max(1, int(limite)))
        return [{'time': t, 'metrica': nome, 'chance_pct': _r(v)} for t, v in top[['time', coluna]].itertuples(index=False)]

    def chance_na_posicao(self, nome: str, posicao: int) -> dict:
        time = self._exigir_time(nome)
        linha = self.posicoes.loc[self.posicoes['time'].eq(time) & self.posicoes['posicao'].eq(int(posicao))]
        chance = 0.0 if linha.empty else float(linha['probabilidade'].iloc[0])
        return {'time': time, 'posicao': int(posicao), 'chance_pct': round(chance, 1)}
