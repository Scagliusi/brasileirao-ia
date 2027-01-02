"""Modo pré-temporada: prever uma temporada que ainda não começou.

O fluxo normal simula o resto de uma temporada em andamento, a partir da tabela
real. Antes do primeiro jogo não existe tabela, então aqui o ponto de partida é:

- tabela zerada para os times da temporada nova;
- médias recentes (EWM) e Elo como terminaram na temporada anterior;
- Elo puxado de volta para 1500 com o mesmo alpha do `calcula_elo_atual`
  (0,75: cada time mantém 75% da distância para a média);
- times promovidos sem histórico recente recebem a média dos rebaixados
  da temporada anterior (Elo, médias gerais e médias por mando).

Nada disso altera features, treino ou Monte Carlo: só monta o estado inicial.
"""
from __future__ import annotations

import inspect

import pandas as pd

from src.simulation.estados import calcula_elo_atual

ALPHA_ELO = inspect.signature(calcula_elo_atual).parameters['alpha'].default
CAMPOS_EWM = ['pontos_ewm_atual', 'gols_ewm_atual', 'gols_sofridos_ewm_atual', 'vitoria_ewm_atual']
CAMPOS_MANDO = ['pontos_ewm_mando_atual', 'gols_ewm_mando_atual',
                'gols_sofridos_ewm_mando_atual', 'vitoria_ewm_mando_atual']
ZERADOS = ['jogos', 'pontos', 'vitorias', 'gols_pro', 'gols_contra', 'saldo_gols']


def gerar_calendario(times: list[str], temporada: int, inicio: str | None = None) -> pd.DataFrame:
    """Turno e returno em rodízio (método do círculo), uma rodada por semana.

    Só é usado quando a API ainda não publicou o calendário. As datas são
    fictícias e servem apenas para ordenar os jogos na simulação.
    """
    times = list(times)
    if len(times) < 2 or len(times) % 2:
        raise ValueError('A lista de times precisa ter um número par de times (normalmente 20).')
    if len(set(times)) != len(times):
        raise ValueError('A lista de times tem nomes repetidos.')
    inicio = pd.Timestamp(inicio or f'{temporada}-04-01 16:00')
    n, fixos, gira = len(times), times[0], times[1:]
    turno = []
    for r in range(n - 1):
        ordem = [fixos] + gira
        jogos = [(ordem[i], ordem[n - 1 - i]) for i in range(n // 2)]
        # alterna o mando do time fixo para equilibrar casa e fora
        if r % 2:
            jogos[0] = jogos[0][::-1]
        turno.append(jogos)
        gira = gira[-1:] + gira[:-1]
    linhas = []
    for r, jogos in enumerate(turno + [[(v, m) for m, v in rodada] for rodada in turno], 1):
        data = inicio + pd.Timedelta(days=7 * (r - 1))
        for k, (m, v) in enumerate(jogos):
            linhas.append(dict(id_api=None, ano_campeonato=temporada, data=data + pd.Timedelta(minutes=k),
                               rodada=r, time_mandante=m, time_visitante=v,
                               gols_mandante=None, gols_visitante=None, status='SCHEDULED'))
    return pd.DataFrame(linhas)


def montar_pre_temporada(times: list[str], estado_tabela_ant: pd.DataFrame, estado_inicial_ant: pd.DataFrame,
                         estado_mando_ant: pd.DataFrame, temporada: int):
    """Estado inicial da temporada nova a partir do fim da anterior.

    Devolve (estado_tabela, estado_inicial, estado_ewm_mando_atual, avisos).
    """
    times = sorted(times)
    anteriores = set(estado_inicial_ant['time'])
    promovidos = [t for t in times if t not in anteriores]
    rebaixados = estado_tabela_ant.tail(4)['time'].tolist()

    base = estado_inicial_ant.set_index('time')
    media_rebaixados = base.loc[rebaixados, CAMPOS_EWM + ['elo_atual']].mean()
    linhas = []
    for t in times:
        origem = base.loc[t] if t in anteriores else media_rebaixados
        linha = {'time': t, **{c: 0 for c in ZERADOS}, **{c: float(origem[c]) for c in CAMPOS_EWM}}
        linha['elo_atual'] = 1500 + ALPHA_ELO * (float(origem['elo_atual']) - 1500)
        linhas.append(linha)
    estado_inicial = pd.DataFrame(linhas)
    estado_tabela = estado_inicial[['time'] + ZERADOS].copy()

    mando = estado_mando_ant.set_index(['time', 'casa'])
    media_mando = {casa: mando.loc[[(t, casa) for t in rebaixados], CAMPOS_MANDO].mean() for casa in (0, 1)}
    linhas_mando = []
    for t in times:
        for casa in (0, 1):
            origem = mando.loc[(t, casa)] if (t, casa) in mando.index else media_mando[casa]
            linhas_mando.append({'time': t, 'casa': casa, **{c: float(origem[c]) for c in CAMPOS_MANDO}})
    estado_mando = pd.DataFrame(linhas_mando)

    avisos = [f'Previsão de pré-temporada: {temporada} ainda não começou. A simulação parte da tabela zerada, '
              f'com médias recentes e Elo do fim de {temporada - 1}. O Elo foi puxado {round((1 - ALPHA_ELO) * 100)}% '
              'de volta para a média (1500), a mesma regra de virada de temporada do modelo.']
    if promovidos:
        avisos.append(f"Times sem dados de {temporada - 1} na Série A ({', '.join(promovidos)}) começam com a média "
                      f"dos rebaixados de {temporada - 1} ({', '.join(rebaixados)}).")
    return estado_tabela, estado_inicial, estado_mando, avisos


def ler_lista_de_times(caminho) -> list[str]:
    linhas = [l.strip() for l in open(caminho, encoding='utf-8').read().splitlines()]
    return [l for l in linhas if l and not l.startswith('#')]


def obter_calendario(temporada: int, buscar=None, pasta_dados=None) -> tuple[pd.DataFrame, str]:
    """Calendário da temporada nova: da API, se já saiu; senão, gerado da lista de times.

    A lista fica em src/data/times_<temporada>.txt, um time por linha, com os nomes
    escritos como aparecem nos dados (ex.: "EC Bahia").
    """
    from pathlib import Path
    from src.config import RAIZ
    from src.data.api_football import buscar_jogos_brasileirao
    from src.data.preparar_dados import padroniza_jogos
    buscar = buscar or buscar_jogos_brasileirao
    arquivo = Path(pasta_dados or RAIZ / 'src/data') / f'times_{temporada}.txt'
    motivo = 'a API não devolveu jogos'
    try:
        jogos = padroniza_jogos(buscar(temporada), origem='api')
    except Exception as erro:  # temporada ainda não publicada, sem acesso no plano da API etc.
        jogos, motivo = None, f'a API respondeu: {erro}'
    if jogos is not None and not jogos.empty and jogos['data'].dt.year.max() < temporada:
        # A API pode responder com a temporada anterior enquanto a nova não foi publicada.
        jogos, motivo = None, f'a API ainda só tem jogos de {int(jogos["data"].dt.year.max())}'
    if jogos is not None and not jogos.empty:
        if jogos['status'].eq('FINISHED').any():
            raise ValueError(f'A temporada {temporada} já começou. Use "Gerar nova previsão" (fluxo normal).')
        return jogos.reset_index(drop=True), 'api'
    if arquivo.exists():
        return gerar_calendario(ler_lista_de_times(arquivo), temporada), 'lista'
    raise ValueError(f'O calendário de {temporada} ainda não está disponível ({motivo}). Crie o arquivo '
                     f'{arquivo} com os 20 times, um por linha, escritos como aparecem nos dados.')
