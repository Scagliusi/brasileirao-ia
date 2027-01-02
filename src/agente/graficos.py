"""Gráficos que acompanham as respostas do agente, feitos só com os dados consultados."""
from __future__ import annotations

import altair as alt
import pandas as pd

from src.agente.dados import DadosBrasileirao

# Paleta do painel: azul em destaque, âmbar para contraste e vermelho só para risco.
AZUL, AZUL_CLARO, AZUL_ESCURO = '#1D4ED8', '#60A5FA', '#1E3A8A'
CINZA, VERMELHO, AMBAR = '#CBD5E1', '#DC2626', '#F59E0B'
COR_RESULTADO = {'V': AZUL, 'E': CINZA, 'D': VERMELHO}


def grafico_jogo(jogo: dict) -> alt.Chart:
    """Barra única dividida em vitória do mandante, empate e vitória do visitante."""
    m, v = jogo['mandante'], jogo['visitante']
    df = pd.DataFrame({'Resultado': [f'Vitória {m}', 'Empate', f'Vitória {v}'],
                       'Chance': [jogo['vitoria_mandante_pct'], jogo['empate_pct'], jogo['vitoria_visitante_pct']],
                       'ordem': [0, 1, 2]})
    df['rotulo'] = df['Chance'].map(lambda x: f'{x:.1f}%'.replace('.', ','))
    base = alt.Chart(df).encode(
        x=alt.X('Chance:Q', stack='zero', axis=None, scale=alt.Scale(domain=[0, 100])),
        order='ordem:O')
    barras = base.mark_bar(height=46).encode(
        color=alt.Color('Resultado:N', scale=alt.Scale(domain=df['Resultado'].tolist(), range=[AZUL, CINZA, AMBAR]),
                        legend=alt.Legend(orient='top', title=None)),
        tooltip=['Resultado', alt.Tooltip('Chance:Q', format='.1f')])
    textos = base.mark_text(color='white', fontWeight='bold', fontSize=14).encode(
        x=alt.X('centro:Q'), text='rotulo:N').transform_window(
        acumulado='sum(Chance)', sort=[alt.SortField('ordem')]).transform_calculate(
        centro='datum.acumulado - datum.Chance / 2')
    return (barras + textos).properties(height=80, title=f'{m} x {v}')


def grafico_chances(perfis: list[dict]) -> alt.Chart:
    """Título, G4, G6 e Z4 lado a lado para um ou dois times."""
    linhas = [{'Time': p['time'], 'Métrica': nome, 'Chance': p[chave] or 0.0}
              for p in perfis for chave, nome in [('chance_titulo_pct', 'Título'), ('chance_g4_pct', 'G4'),
                                                  ('chance_g6_pct', 'G6'), ('chance_z4_pct', 'Z4')]]
    df = pd.DataFrame(linhas)
    cores = [AZUL, AMBAR][:len(perfis)]
    base = alt.Chart(df).encode(
        x=alt.X('Métrica:N', sort=['Título', 'G4', 'G6', 'Z4'], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset='Time:N',
        y=alt.Y('Chance:Q', title='Chance (%)', scale=alt.Scale(domain=[0, 100])))
    barras = base.mark_bar(cornerRadiusEnd=3).encode(
        color=alt.Color('Time:N', scale=alt.Scale(range=cores), legend=alt.Legend(orient='top', title=None)),
        tooltip=['Time', 'Métrica', alt.Tooltip('Chance:Q', format='.1f')])
    textos = base.mark_text(dy=-7, fontSize=11).encode(text=alt.Text('Chance:Q', format='.0f'))
    return (barras + textos).properties(height=230, title='Chances no fim do campeonato (segundo o modelo)')


def grafico_forma(perfis: list[dict]) -> alt.Chart | None:
    """Quadradinhos V/E/D dos últimos jogos."""
    linhas = [{'Time': p['time'], 'Jogo': i + 1, 'Resultado': j['resultado'],
               'Detalhe': f"{j['placar']} {j['mando']} contra {j['adversario']} ({j['data']})"}
              for p in perfis for i, j in enumerate(p.get('ultimos_jogos') or [])]
    if not linhas:
        return None
    df = pd.DataFrame(linhas)
    base = alt.Chart(df).encode(x=alt.X('Jogo:O', title='Últimos jogos (mais recente à direita)', axis=alt.Axis(labels=False, ticks=False)),
                                y=alt.Y('Time:N', title=None))
    quadros = base.mark_square(size=900).encode(
        color=alt.Color('Resultado:N', scale=alt.Scale(domain=list(COR_RESULTADO), range=list(COR_RESULTADO.values())),
                        legend=None), tooltip=['Time', 'Resultado', 'Detalhe'])
    letras = base.mark_text(color='white', fontWeight='bold').encode(text='Resultado:N')
    return (quadros + letras).properties(height=45 * df['Time'].nunique() + 30, title='Forma recente')


def grafico_posicoes(dados: DadosBrasileirao, time: str) -> alt.Chart:
    dist = dados.posicoes.loc[dados.posicoes['time'].eq(time)].sort_values('posicao')
    return alt.Chart(dist).mark_bar(color=AZUL, cornerRadiusEnd=3).encode(
        x=alt.X('posicao:O', title='Posição final'), y=alt.Y('probabilidade:Q', title='Chance (%)'),
        tooltip=['posicao', alt.Tooltip('probabilidade:Q', format='.1f')]).properties(
        height=200, title=f'{time}: chance de terminar em cada posição')


def grafico_ranking(itens: list[dict]) -> alt.Chart:
    df = pd.DataFrame(itens)
    metrica = df['metrica'].iloc[0]
    cor = VERMELHO if metrica.startswith('Z4') else AZUL
    base = alt.Chart(df).encode(y=alt.Y('time:N', sort='-x', title=None),
                                x=alt.X('chance_pct:Q', title='Chance (%)', scale=alt.Scale(domain=[0, 100])))
    return (base.mark_bar(color=cor, cornerRadiusEnd=3) +
            base.mark_text(align='left', dx=4).encode(text=alt.Text('chance_pct:Q', format='.1f'))).properties(
        height=32 * len(df) + 30, title=f'Maiores chances: {metrica}')


def graficos_para(passos, dados: DadosBrasileirao) -> list[alt.Chart]:
    """Escolhe os gráficos pelas consultas que o agente fez. Cada passo é (ferramenta, argumentos, ok)."""
    graficos, vistos = [], set()
    for nome, args, ok in passos:
        chave = (nome, tuple(sorted(args.items())))
        if not ok or chave in vistos:
            continue
        vistos.add(chave)
        try:
            if nome in ('analisar_confronto', 'prever_jogo'):
                analise = dados.analisar_confronto(args['time_a'], args['time_b'])
                if analise['jogo']['encontrado']:
                    graficos.append(grafico_jogo(analise['jogo']))
                graficos.append(grafico_chances(analise['times']))
                forma = grafico_forma(analise['times'])
                if forma is not None:
                    graficos.append(forma)
            elif nome == 'resumo_do_time':
                perfil = dados.perfil_time(args['time'])
                graficos += [grafico_chances([perfil]), grafico_posicoes(dados, perfil['time'])]
                forma = grafico_forma([perfil])
                if forma is not None:
                    graficos.append(forma)
            elif nome == 'ranking_de_chances':
                graficos.append(grafico_ranking(dados.ranking(args.get('metrica', 'titulo'), args.get('limite', 5))))
        except ValueError:  # time que não existe: o texto já explica
            continue
    return graficos
