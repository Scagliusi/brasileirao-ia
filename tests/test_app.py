import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import pandas as pd
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/'app/streamlit_app.py'

def fixture():
    real=pd.DataFrame({'id':[1,2], 'execucao_id':[2,2], 'posicao':[1,2], 'time':['A','B'],
        'jogos':[1,1],'pontos':[3,0],'vitorias':[1,0],'gols_pro':[1,0],'gols_contra':[0,1],'saldo_gols':[1,-1]})
    resumo=pd.DataFrame({'id':[1,2],'execucao_id':[2,2],'time':['A','B'],'prob_titulo':[80.,20.],
        'prob_g4':[100.,100.],'prob_g6':[100.,100.],'prob_z4':[0.,0.],'posicao_media':[1.2,1.8]})
    pos=pd.DataFrame({'id':[1,2,3,4],'execucao_id':[2]*4,'time':['A','A','B','B'],
        'posicao':[1,2,1,2],'probabilidade':[80.,20.,20.,80.]})
    jogos=pd.DataFrame({'id':[1],'execucao_id':[2],'id_api':[123],'rodada':[2],
        'data_jogo':[pd.Timestamp('2026-10-01')],'mandante':['B'],'visitante':['A'],
        'prob_h':[30.],'prob_d':[20.],'prob_a':[50.],'odd_justa_h':[3.333],'odd_justa_d':[5.],'odd_justa_a':[2.]})
    hist=pd.DataFrame([dict(id=2,temporada=2026,num_simulacoes=1000,metadados=json.dumps({'seed':42,'avisos':[]}))])
    return hist,{'classificacao_atual':real,'probabilidades_times':resumo,'probabilidades_posicao':pos,'probabilidades_jogos':jogos}

class AppTests(TestCase):
    def setUp(self):
        import streamlit as st
        st.cache_data.clear()

    def test_painel_e_filtros(self):
        hist,tabelas=fixture()
        with patch('src.data.persistencia.listar_execucoes',return_value=hist), patch('src.data.persistencia.ler_resultados',return_value=(2,tabelas)):
            app=AppTest.from_file(str(APP),default_timeout=20).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.tabs),5)
            self.assertEqual(app.metric[0].value,'2')
            next(s for s in app.selectbox if s.label=='Escolha seu time').select('B')
            app.run()
            self.assertFalse(app.exception)
            next(s for s in app.selectbox if s.label=='Filtrar time').select('A')
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get('download_button')),4)

    def test_pergunte_sem_chave(self):
        hist,tabelas=fixture()
        with patch('src.data.persistencia.listar_execucoes',return_value=hist), patch('src.data.persistencia.ler_resultados',return_value=(2,tabelas)), \
             patch.dict('os.environ',{'ANTHROPIC_API_KEY':'','ANTHROPIC_AUTH_TOKEN':'','BRASILEIRAO_IA_PROVEDOR':'simples'}):
            app=AppTest.from_file(str(APP),default_timeout=20).run()
            app.chat_input[0].set_value('quem ganha B x A?').run()
            self.assertFalse(app.exception)
            textos=' '.join(m.value for m in app.markdown)
            self.assertIn('Vitória do B: 30,0%',textos)

    def test_sem_publicacao(self):
        with patch('src.data.persistencia.listar_execucoes',return_value=pd.DataFrame()):
            app=AppTest.from_file(str(APP),default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.info)

    def test_banco_indisponivel(self):
        with patch('src.data.persistencia.listar_execucoes',side_effect=RuntimeError('teste')):
            app=AppTest.from_file(str(APP),default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)


class JogosDaTemporadaTests(TestCase):
    def setUp(self):
        import streamlit as st
        st.cache_data.clear()
        st.cache_resource.clear()

    def test_reais_e_previsoes_separados(self):
        import tempfile
        import joblib
        hist, tabelas = fixture()
        reais = pd.DataFrame({'ano_campeonato': [2025, 2026], 'data': pd.to_datetime(['2025-05-01', '2026-09-01']),
                              'rodada': [1, 1], 'time_mandante': ['A', 'A'], 'time_visitante': ['B', 'B'],
                              'gols_mandante': [2, 1], 'gols_visitante': [0, 1]})
        with tempfile.TemporaryDirectory() as pasta:
            joblib.dump({'df_completo': reais}, Path(pasta) / 'dados.joblib')
            with patch('src.data.persistencia.listar_execucoes', return_value=hist), \
                 patch('src.data.persistencia.ler_resultados', return_value=(2, tabelas)), \
                 patch('src.config.ARTEFATOS', Path(pasta)):
                app = AppTest.from_file(str(APP), default_timeout=20).run()
                metricas = {m.label: m.value for m in app.metric}
                self.assertEqual((metricas['Situação'], metricas['Jogos reais'], metricas['Previsões da IA']),
                                 ('Em andamento', '1', '1'))
                next(s for s in app.selectbox if s.label == 'Temporada').select(2025).run()
                metricas = {m.label: m.value for m in app.metric}
                self.assertEqual(metricas['Situação'], 'Finalizada')
                self.assertFalse(app.exception)
