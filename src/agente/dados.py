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

# Apelidos comuns -> nome (ou parte do nome) como aparece nos dados
APELIDOS = {
    'timao': 'corinthians', 'coringao': 'corinthians', 'verdao': 'palmeiras', 'porco': 'palmeiras',
    'mengao': 'flamengo', 'mengo': 'flamengo', 'fla': 'flamengo', 'flu': 'fluminense', 'fluzao': 'fluminense',
    'fogao': 'botafogo', 'glorioso': 'botafogo', 'vascao': 'vasco', 'galo': 'atletico mg',
    'atletico mineiro': 'atletico mg', 'raposa': 'cruzeiro', 'peixe': 'santos', 'colorado': 'internacional',
    'inter': 'internacional', 'imortal': 'gremio', 'tricolor gaucho': 'gremio', 'furacao': 'athletico',
    'atletico paranaense': 'athletico', 'athletico paranaense': 'athletico', 'chape': 'chapecoense',
    'vozao': 'ceara', 'leao do pici': 'fortaleza', 'spfc': 'sao paulo', 'tricolor paulista': 'sao paulo',
    'massa bruta': 'bragantino', 'braga': 'bragantino', 'esquadrao': 'bahia', 'tricolor de aco': 'bahia',
    'leao da barra': 'vitoria', 'leao da ilha': 'sport', 'coxa': 'coritiba', 'dourado': 'cuiaba',
    'juve': 'juventude', 'papo': 'juventude', 'dragao': 'goias', 'tigre': 'criciuma',
}
# Palavras que não identificam um time sozinhas ("EC Bahia" -> "bahia")
GENERICAS = {'ec', 'sc', 'fc', 'rb', 'ac', 'cr', 'clube', 'esporte', 'futebol', 'de', 'do', 'da'}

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


def pct(valor) -> str:
    """26.04 -> '26,0%'."""
    return 'sem dado' if valor is None else f'{float(valor):.1f}%'.replace('.', ',')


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
    extras: dict | None = None  # {'estado': DataFrame, 'jogos': DataFrame} do último pipeline

    # ---------- nomes de times ----------
    @property
    def times(self) -> list[str]:
        return sorted(self.classificacao['time'].tolist())

    def _padroes(self) -> list[tuple[str, str]]:
        """Formas de citar cada time: nome completo, nome sem 'EC'/'FC'... e apelidos."""
        padroes = []
        for t in self.times:
            nome = normalizar(t)
            nucleo = ' '.join(p for p in nome.split() if p not in GENERICAS)
            padroes += [(nome, t)] + ([(nucleo, t)] if len(nucleo) >= 4 and nucleo != nome else [])
        for apelido, alvo in APELIDOS.items():
            time = self._por_nome(alvo)
            if time:
                padroes.append((apelido, time))
        return sorted(set(padroes), key=lambda p: -len(p[0]))  # mais longos primeiro

    def _por_nome(self, alvo: str) -> str | None:
        mapa = {normalizar(t): t for t in self.times}
        if alvo in mapa:
            return mapa[alvo]
        parciais = {t for n, t in mapa.items() if n.startswith(alvo) or alvo in n.split()
                    or ' '.join(p for p in n.split() if p not in GENERICAS) == alvo}
        return parciais.pop() if len(parciais) == 1 else None

    def encontrar_time(self, nome: str) -> str | None:
        """Aceita nome parcial, sem acento ou apelido ('sao paulo', 'timao', 'bahia')."""
        alvo = normalizar(nome)
        if not alvo:
            return None
        if alvo in APELIDOS and self._por_nome(APELIDOS[alvo]):
            return self._por_nome(APELIDOS[alvo])
        achado = self._por_nome(alvo)
        if achado:
            return achado
        mapa = {normalizar(t): t for t in self.times}
        parecidos = difflib.get_close_matches(alvo, list(mapa), n=1, cutoff=0.75)
        return mapa[parecidos[0]] if parecidos else None

    def times_no_texto(self, texto: str) -> list[str]:
        """Times citados numa frase (por nome ou apelido), na ordem em que aparecem."""
        frase = f' {normalizar(texto)} '
        ocupado = [False] * len(frase)
        achados = {}
        for padrao, time in self._padroes():
            inicio = frase.find(f' {padrao} ')
            while inicio >= 0:
                fim = inicio + len(padrao) + 2
                if not any(ocupado[inicio + 1:fim - 1]):
                    ocupado[inicio + 1:fim - 1] = [True] * (fim - inicio - 2)
                    achados.setdefault(time, inicio)
                inicio = frase.find(f' {padrao} ', inicio + 1)
        return [t for t, _ in sorted(achados.items(), key=lambda x: x[1])]

    def citados_fora(self, texto: str) -> list[str]:
        """Apelidos conhecidos de times que não estão nesta execução (ex.: time de outra série)."""
        frase = f' {normalizar(texto)} '
        fora = []
        for apelido, alvo in APELIDOS.items():
            if f' {apelido} ' in frase or f' {alvo} ' in frase:
                if not self._por_nome(alvo) and alvo not in fora:
                    fora.append(alvo)
        return fora

    def _exigir_time(self, nome: str) -> str:
        time = self.encontrar_time(nome)
        if time is None:
            raise ValueError(f'Time "{nome}" não encontrado. Times disponíveis: {", ".join(self.times)}.')
        return time

    # ---------- dados extras do último pipeline (Elo, médias e jogos) ----------
    def _estado(self, time: str) -> dict | None:
        estado = (self.extras or {}).get('estado')
        if estado is None:
            return None
        linha = estado.loc[estado['time'].eq(time)]
        return None if linha.empty else linha.iloc[0].to_dict()

    def forma_recente(self, nome: str, n: int = 5) -> dict:
        """Últimos jogos do time na temporada, do mais antigo ao mais recente."""
        time = self._exigir_time(nome)
        jogos = (self.extras or {}).get('jogos')
        if jogos is None:
            return {'time': time, 'disponivel': False}
        j = jogos.loc[jogos['time_mandante'].eq(time) | jogos['time_visitante'].eq(time)]
        j = j.dropna(subset=['gols_mandante', 'gols_visitante']).sort_values(['data', 'rodada']).tail(n)
        lista = []
        for _, jogo in j.iterrows():
            casa = jogo['time_mandante'] == time
            pro, contra = (jogo['gols_mandante'], jogo['gols_visitante']) if casa else (jogo['gols_visitante'], jogo['gols_mandante'])
            lista.append({'data': str(pd.Timestamp(jogo['data']).date()), 'mando': 'casa' if casa else 'fora',
                          'adversario': jogo['time_visitante'] if casa else jogo['time_mandante'],
                          'placar': f'{int(pro)}x{int(contra)}', 'resultado': 'V' if pro > contra else ('E' if pro == contra else 'D')})
        pontos = sum({'V': 3, 'E': 1, 'D': 0}[x['resultado']] for x in lista)
        return {'time': time, 'disponivel': True, 'sequencia': ''.join(x['resultado'] for x in lista),
                'pontos_nos_ultimos': pontos, 'jogos': lista}

    def perfil_time(self, nome: str) -> dict:
        """Resumo do time + Elo e médias recentes do último pipeline, quando existirem."""
        perfil = self.resumo_time(nome)
        estado = self._estado(perfil['time'])
        if estado:
            perfil.update({'elo': _r(estado.get('elo_atual'), 0),
                           'media_pontos_recente': _r(estado.get('pontos_ewm_atual'), 2),
                           'media_gols_recente': _r(estado.get('gols_ewm_atual'), 2),
                           'media_gols_sofridos_recente': _r(estado.get('gols_sofridos_ewm_atual'), 2)})
        forma = self.forma_recente(perfil['time'])
        if forma['disponivel']:
            perfil['forma_recente'] = forma['sequencia']
            perfil['ultimos_jogos'] = forma['jogos']
        return perfil

    def analisar_confronto(self, time_a: str, time_b: str) -> dict:
        """Tudo sobre um jogo: probabilidades, os dois times e insights calculados dos dados."""
        jogo = self.prever_jogo(time_a, time_b)
        a, b = jogo.get('mandante', jogo.get('time_a')), jogo.get('visitante', jogo.get('time_b'))
        pa, pb = self.perfil_time(a), self.perfil_time(b)
        return {'jogo': jogo, 'times': [pa, pb], 'insights': _insights(jogo, pa, pb)}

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


EMPATE_TIPICO = 26.0  # % de empates aproximada no Brasileirão, só para comparar


def _insights(jogo: dict, a: dict, b: dict) -> list[str]:
    """Frases curtas tiradas só dos números (nada inventado)."""
    frases = []
    if jogo.get('encontrado'):
        m, v = jogo['mandante'], jogo['visitante']
        pm, pe, pv = jogo['vitoria_mandante_pct'], jogo['empate_pct'], jogo['vitoria_visitante_pct']
        fav, pfav, outro, poutro = (m, pm, v, pv) if pm >= pv else (v, pv, m, pm)
        if abs(pm - pv) < 5:
            frases.append(f'Jogo equilibrado: {m} {pct(pm)} x {pct(pv)} {v}.')
        else:
            frases.append(f'{fav} é favorito: {pct(pfav)} contra {pct(poutro)} do {outro}.')
        nivel = 'acima' if pe > EMPATE_TIPICO + 2 else ('abaixo' if pe < EMPATE_TIPICO - 2 else 'perto')
        frases.append(f'Empate tem {pct(pe)} de chance, {nivel} da média do campeonato (cerca de {EMPATE_TIPICO:.0f}%).')
    dif = a['pontos'] - b['pontos']
    if dif:
        lider, atras = (a, b) if dif > 0 else (b, a)
        frases.append(f"Na tabela, {lider['time']} ({lider['posicao_atual']}º) tem {abs(dif)} pontos a mais que {atras['time']} ({atras['posicao_atual']}º).")
    else:
        frases.append(f"Os dois têm {a['pontos']} pontos na tabela.")
    if a.get('elo') and b.get('elo'):
        de = a['elo'] - b['elo']
        melhor = a['time'] if de > 0 else b['time']
        frases.append(f'Pelo Elo, {melhor} é mais forte ({abs(de):.0f} pontos de diferença).')
    if a.get('forma_recente') and b.get('forma_recente'):
        frases.append(f"Forma recente: {a['time']} {a['forma_recente']}, {b['time']} {b['forma_recente']}.")
    for t in (a, b):
        if t['chance_titulo_pct'] and t['chance_titulo_pct'] >= 5:
            frases.append(f"{t['time']} ainda briga pelo título ({pct(t['chance_titulo_pct'])}).")
        elif t['chance_z4_pct'] and t['chance_z4_pct'] >= 10:
            frases.append(f"{t['time']} corre risco de Z4 ({pct(t['chance_z4_pct'])}).")
    return frases


def carregar_extras(pasta, temporada: int | None = None) -> dict | None:
    """Lê artifacts/dados.joblib (gerado pelo próprio pipeline) para Elo, médias e jogos da temporada."""
    from pathlib import Path
    caminho = Path(pasta) / 'dados.joblib'
    if not caminho.exists():
        return None
    import joblib
    dados = joblib.load(caminho)
    if temporada is not None and dados.get('temporada') != temporada:
        return None
    jogos = dados['df_completo']
    return {'estado': dados['estado_inicial'],
            'jogos': jogos.loc[jogos['ano_campeonato'].eq(dados['temporada'])]}


def carregar_jogos_reais(pasta) -> pd.DataFrame | None:
    """Todos os jogos já realizados (CSV + API) que o pipeline salvou em artifacts/dados.joblib."""
    from pathlib import Path
    caminho = Path(pasta) / 'dados.joblib'
    if not caminho.exists():
        return None
    import joblib
    return joblib.load(caminho)['df_completo']
