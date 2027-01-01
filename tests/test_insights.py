import tempfile
from pathlib import Path
from unittest import TestCase
import joblib
import pandas as pd
from src.agente.dados import DadosBrasileirao, carregar_extras, pct
from src.agente.agente import responder_offline
from src.agente.graficos import graficos_para

TIMES = ['Corinthians', 'Palmeiras', 'EC Bahia', 'Atlético-MG', 'São Paulo']


def dados(extras=None):
    real = pd.DataFrame({'posicao': range(1, 6), 'time': TIMES, 'jogos': 10, 'pontos': [25, 22, 18, 15, 10],
                         'vitorias': [8, 7, 5, 4, 2], 'gols_pro': 15, 'gols_contra': 10, 'saldo_gols': 5})
    resumo = pd.DataFrame({'time': TIMES, 'prob_titulo': [60., 30., 8., 2., 0.], 'prob_g4': [99., 95., 60., 40., 6.],
                           'prob_g6': [100., 99., 85., 70., 46.], 'prob_z4': [0., 0., 1., 4., 40.],
                           'posicao_media': [1.5, 2.2, 3.4, 4.0, 4.9]})
    posicoes = pd.DataFrame([(t, p, 20.) for t in TIMES for p in range(1, 6)], columns=['time', 'posicao', 'probabilidade'])
    jogos = pd.DataFrame({'id_api': [1], 'rodada': [11], 'data_jogo': [pd.Timestamp('2027-05-01')],
                          'mandante': ['Corinthians'], 'visitante': ['Palmeiras'], 'prob_h': [35.5], 'prob_d': [27.4],
                          'prob_a': [37.1], 'odd_justa_h': [2.8], 'odd_justa_d': [3.6], 'odd_justa_a': [2.7]})
    return DadosBrasileirao(real, resumo, posicoes, jogos, {'temporada': 2027}, extras)


def extras():
    estado = pd.DataFrame({'time': TIMES, 'elo_atual': [1620., 1600., 1520., 1510., 1450.],
                           'pontos_ewm_atual': 1.5, 'gols_ewm_atual': 1.2, 'gols_sofridos_ewm_atual': 1.0})
    jogos = pd.DataFrame({'ano_campeonato': 2027, 'data': pd.date_range('2027-04-01', periods=3, freq='7D'),
                          'rodada': [8, 9, 10], 'time_mandante': ['Corinthians', 'EC Bahia', 'Palmeiras'],
                          'time_visitante': ['São Paulo', 'Corinthians', 'Corinthians'],
                          'gols_mandante': [2, 1, 0], 'gols_visitante': [0, 1, 1]})
    return {'estado': estado, 'jogos': jogos}


class InsightsTests(TestCase):
    def test_apelidos_e_nomes_curtos(self):
        d = dados()
        self.assertEqual(d.times_no_texto('chances do Timão empatar contra o verdao'), ['Corinthians', 'Palmeiras'])
        self.assertEqual(d.times_no_texto('bahia x galo'), ['EC Bahia', 'Atlético-MG'])
        self.assertEqual(d.times_no_texto('jogo do sao paulo'), ['São Paulo'])
        self.assertEqual(d.encontrar_time('spfc'), 'São Paulo')
        self.assertEqual(d.citados_fora('Corinthians x Chapecoense'), ['chapecoense'])

    def test_forma_e_elo(self):
        d = dados(extras())
        forma = d.forma_recente('Corinthians')
        self.assertEqual(forma['sequencia'], 'VEV')
        self.assertEqual(forma['pontos_nos_ultimos'], 7)
        perfil = d.perfil_time('timao')
        self.assertEqual(perfil['elo'], 1620)
        self.assertEqual(perfil['forma_recente'], 'VEV')

    def test_confronto_com_insights(self):
        analise = dados(extras()).analisar_confronto('Palmeiras', 'Corinthians')
        self.assertTrue(analise['jogo']['encontrado'])
        texto = ' '.join(analise['insights'])
        self.assertIn('Jogo equilibrado', texto)
        self.assertIn('27,4%', texto)
        self.assertIn('Corinthians (1º) tem 3 pontos a mais', texto)
        self.assertIn('Pelo Elo, Corinthians', texto)

    def test_resposta_simples_de_empate(self):
        r = responder_offline('Quais as chances do Corinthians empatar no jogo contra o Palmeiras?', dados(extras()))
        self.assertTrue(r.texto.startswith('Segundo o modelo, o empate tem **27,4%**'))
        r = responder_offline('Corinthians x Chapecoense', dados())
        self.assertIn('Chapecoense não está no campeonato', r.texto)

    def test_graficos(self):
        d = dados(extras())
        graficos = graficos_para([('analisar_confronto', {'time_a': 'Corinthians', 'time_b': 'Palmeiras'}, True)], d)
        self.assertEqual(len(graficos), 3)  # jogo, chances e forma
        for g in graficos:
            g.to_dict()  # valida o gráfico
        self.assertEqual(len(graficos_para([('resumo_do_time', {'time': 'Zzz'}, True)], d)), 0)
        self.assertEqual(len(graficos_para([('ranking_de_chances', {'metrica': 'z4', 'limite': 3}, True)], d)), 1)

    def test_carregar_extras(self):
        with tempfile.TemporaryDirectory() as pasta:
            self.assertIsNone(carregar_extras(pasta, 2027))
            e = extras()
            joblib.dump({'temporada': 2027, 'estado_inicial': e['estado'], 'df_completo': e['jogos']}, Path(pasta) / 'dados.joblib')
            self.assertEqual(len(carregar_extras(pasta, 2027)['jogos']), 3)
            self.assertIsNone(carregar_extras(pasta, 2026))

    def test_pct(self):
        self.assertEqual(pct(26.04), '26,0%')
