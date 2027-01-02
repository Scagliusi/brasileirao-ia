import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.simulation.pre_temporada import ALPHA_ELO, gerar_calendario, montar_pre_temporada, obter_calendario
from pipeline import pre_temporada, treinar, simular

TIMES = ['EC Bahia', 'Flamengo', 'Santos', 'Goiás']


def jogos(ano, times=TIMES):
    linhas = []
    for i, (m, v) in enumerate((m, v) for m in times for v in times if m != v):
        linhas.append(dict(id_api=ano * 100 + i, ano_campeonato=ano, data=f'{ano}-05-{i + 1:02d}T20:00:00Z',
                           rodada=i + 1, time_mandante=m, time_visitante=v, gols_mandante=i % 3,
                           gols_visitante=(i // 3) % 3, status='FINISHED'))
    return pd.DataFrame(linhas)


class CalendarioTests(unittest.TestCase):
    def test_turno_e_returno(self):
        c = gerar_calendario([f'T{i}' for i in range(20)], 2027)
        self.assertEqual((len(c), c['rodada'].max()), (380, 38))
        self.assertEqual(len(set(zip(c['time_mandante'], c['time_visitante']))), 380)
        por_rodada = c.groupby('rodada').apply(lambda d: len(set(d['time_mandante']) | set(d['time_visitante'])))
        self.assertTrue((por_rodada == 20).all())
        self.assertTrue(c['status'].eq('SCHEDULED').all())
        with self.assertRaises(ValueError):
            gerar_calendario(['A', 'B', 'C'], 2027)

    def test_calendario_da_api_ou_da_lista(self):
        def api_fora(ano):
            raise RuntimeError('404 temporada não encontrada')
        with tempfile.TemporaryDirectory() as pasta:
            with self.assertRaisesRegex(ValueError, 'times_2027.txt'):
                obter_calendario(2027, api_fora, pasta)
            (Path(pasta) / 'times_2027.txt').write_text('# times de 2027\nA\nB\nC\nD\n', encoding='utf-8')
            calendario, origem = obter_calendario(2027, api_fora, pasta)
            self.assertEqual((origem, len(calendario)), ('lista', 12))
        api = jogos(2027)
        api['status'] = 'SCHEDULED'
        api[['gols_mandante', 'gols_visitante']] = np.nan
        calendario, origem = obter_calendario(2027, lambda ano: api)
        self.assertEqual((origem, len(calendario)), ('api', 12))
        api.loc[0, ['status', 'gols_mandante', 'gols_visitante']] = ['FINISHED', 1, 0]
        with self.assertRaisesRegex(ValueError, 'já começou'):
            obter_calendario(2027, lambda ano: api)


class EstadoInicialTests(unittest.TestCase):
    def test_elo_volta_para_a_media_e_promovidos(self):
        tabela = pd.DataFrame({'time': ['A', 'B', 'C', 'D', 'E', 'F']})
        estado = pd.DataFrame({'time': list('ABCDEF'), 'elo_atual': [1700., 1600., 1400., 1450., 1420., 1430.],
                               'pontos_ewm_atual': 1., 'gols_ewm_atual': 1., 'gols_sofridos_ewm_atual': 1.,
                               'vitoria_ewm_atual': .5})
        mando = pd.DataFrame([{'time': t, 'casa': c, 'pontos_ewm_mando_atual': 1., 'gols_ewm_mando_atual': 1.,
                               'gols_sofridos_ewm_mando_atual': 1., 'vitoria_ewm_mando_atual': .5}
                              for t in 'ABCDEF' for c in (0, 1)])
        tab, ini, man, avisos = montar_pre_temporada(['A', 'B', 'X', 'Y'], tabela, estado, mando, 2027)
        elo = ini.set_index('time')['elo_atual']
        self.assertAlmostEqual(elo['A'], 1500 + ALPHA_ELO * 200)
        media_rebaixados = np.mean([1400., 1450., 1420., 1430.])  # 4 últimos da tabela anterior
        self.assertAlmostEqual(elo['X'], 1500 + ALPHA_ELO * (media_rebaixados - 1500))
        self.assertTrue((tab[['jogos', 'pontos', 'saldo_gols']] == 0).all().all())
        self.assertEqual(len(man), 8)
        self.assertIn('25%', avisos[0])
        self.assertIn('X, Y', avisos[1])


class PipelinePreTemporadaTests(unittest.TestCase):
    def test_ponta_a_ponta(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / 'historico.csv'
            historico = pd.concat([jogos(a) for a in range(2012, 2024)])
            historico['data'] = pd.to_datetime(historico['data'], utc=True).dt.tz_localize(None)
            historico.to_csv(csv, index=False)
            (tmp / 'times_2027.txt').write_text('Flamengo\nSantos\nGoiás\nMirassol\n', encoding='utf-8')

            def api(ano):
                if ano == 2027:
                    raise RuntimeError('404')
                return jogos(ano)

            dados = pre_temporada(csv, 2027, tmp / 'artifacts', buscar=api, pasta_dados=tmp)
            self.assertTrue(dados['estado_inicial']['pontos'].eq(0).all())
            self.assertIn('Mirassol', dados['df_completo'].attrs['avisos'][1])
            treinar(tmp / 'artifacts')
            resultado = simular(5, 42, tmp / 'artifacts')
            self.assertEqual(resultado['temporada'], 2027)
            self.assertEqual(resultado['jogos_realizados'], 0)
            self.assertEqual(len(resultado['probabilidades_jogos']), 12)
            self.assertTrue(np.allclose(resultado['prob_posicao'].sum(axis=1), 100))
            self.assertTrue(any('pré-temporada' in a for a in resultado['avisos']))
            from src.data.persistencia import validar_resultado
            validar_resultado(resultado)  # publicável no banco


if __name__ == '__main__':
    unittest.main()


class PainelPreTemporadaTests(unittest.TestCase):
    def test_aviso_e_botao(self):
        import json
        from unittest.mock import patch
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from tests.test_app import APP, fixture
        st.cache_data.clear()
        hist, tabelas = fixture()
        hist['temporada'] = 2027
        hist['metadados'] = json.dumps({'avisos': ['Previsão de pré-temporada: 2027 ainda não começou.']})
        with patch('src.data.persistencia.listar_execucoes', return_value=hist), \
             patch('src.data.persistencia.ler_resultados', return_value=(2, tabelas)), \
             patch.dict('os.environ', {'FOOTBALL_DATA_KEY': 'x', 'DATABASE_URL': 'sqlite://', 'ANTHROPIC_API_KEY': '', 'BRASILEIRAO_IA_PROVEDOR': 'simples'}), \
             patch('src.agente.atualizacao.rodar_pipeline', return_value=(True, 'ok')) as rodar:
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            self.assertIn('Previsão de pré-temporada 2027', ' '.join(i.value for i in app.info))
            next(b for b in app.button if b.label == 'Prever temporada que não começou').click().run()
            next(b for b in app.button if b.label == 'Confirmar e rodar').click().run()
            self.assertEqual(rodar.call_args.args[2], 'pre_temporada')
            self.assertFalse(app.exception)
