import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from tests.test_app import APP, fixture
from tests.test_agente import dados
from src.agente import atualizacao
from src.agente.agente import responder_offline

CHAVES = {'FOOTBALL_DATA_KEY': 'x', 'DATABASE_URL': 'sqlite://'}


class AtualizacaoTests(TestCase):
    def setUp(self):
        import streamlit as st
        st.cache_data.clear()

    def test_comando_e_o_mesmo_do_cmd(self):
        cmd = atualizacao.comando(2026)
        self.assertEqual(cmd[3:], ['completo', '--temporada', '2026', '--simulacoes', '1000', '--seed', '42'])
        self.assertEqual(atualizacao.ACOES['historico'], ['atualizar'])
        self.assertEqual(atualizacao.ACOES['previsao'], ['treinar', 'simular', 'salvar'])
        self.assertTrue(cmd[2].endswith('pipeline.py'))

    def test_requisitos(self):
        with patch.dict('os.environ', {'FOOTBALL_DATA_KEY': '', 'DATABASE_URL': ''}):
            faltando = atualizacao.verificar_requisitos()
        self.assertTrue(any('FOOTBALL_DATA_KEY' in f for f in faltando))
        self.assertTrue(any('DATABASE_URL' in f for f in faltando))
        with patch.dict('os.environ', CHAVES):
            self.assertEqual(atualizacao.verificar_requisitos(), [])

    def test_rodar_repassa_saida_e_erro(self):
        vistos = []
        with patch.object(atualizacao, 'comando', lambda t, e: [sys.executable, '-c', 'print("ok 1"); print("ok 2")']):
            ok, saida = atualizacao.rodar_pipeline(2026, vistos.append, 'previsao')
        self.assertTrue(ok)
        self.assertIn('ok 2', saida)
        self.assertEqual(saida.count('$ pipeline.py'), 3)  # treinar, simular e salvar
        self.assertTrue(vistos)
        with patch.object(atualizacao, 'comando', lambda t, e: [sys.executable, '-c', 'raise SystemExit(3)']):
            self.assertFalse(atualizacao.rodar_pipeline(2026)[0])

    def test_agente_pede_confirmacao(self):
        with patch.dict('os.environ', CHAVES):
            r = responder_offline('atualiza os dados de 2027', dados())
            self.assertEqual((r.pede_atualizacao, r.acao), (2027, 'completo'))
            with tempfile.TemporaryDirectory() as vazio, patch.object(atualizacao, 'ARTEFATOS', Path(vazio)):
                r = responder_offline('gera uma nova previsao', dados())
        self.assertEqual(r.passos[0].argumentos['acao'], 'previsao')
        self.assertIn('Atualize os dados históricos primeiro', r.texto)  # sem artifacts/dados.joblib
        self.assertIsNone(responder_offline('tabela atualizada', dados()).pede_atualizacao)
        with patch.dict('os.environ', {'FOOTBALL_DATA_KEY': ''}):
            r = responder_offline('atualiza os dados', dados())
        self.assertIsNone(r.pede_atualizacao)
        self.assertIn('FOOTBALL_DATA_KEY', r.texto)

    def test_painel_confirma_antes_de_rodar(self):
        hist, tabelas = fixture()
        with patch('src.data.persistencia.listar_execucoes', return_value=hist), \
             patch('src.data.persistencia.ler_resultados', return_value=(2, tabelas)), \
             patch.dict('os.environ', {**CHAVES, 'ANTHROPIC_API_KEY': '', 'ANTHROPIC_AUTH_TOKEN': '', 'BRASILEIRAO_IA_PROVEDOR': 'simples'}), \
             patch('src.agente.atualizacao.rodar_pipeline', return_value=(True, 'Execução publicada: 3')) as rodar:
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            app.chat_input[0].set_value('atualiza os dados').run()
            self.assertFalse(app.exception)
            rodar.assert_not_called()
            next(b for b in app.button if b.label == 'Confirmar e rodar').click().run()
            self.assertFalse(app.exception)
            rodar.assert_called_once()
            self.assertIn('concluído', ' '.join(s.value for s in app.success))

    def test_botoes_separados_no_fim(self):
        hist, tabelas = fixture()
        with patch('src.data.persistencia.listar_execucoes', return_value=hist), \
             patch('src.data.persistencia.ler_resultados', return_value=(2, tabelas)), \
             patch.dict('os.environ', {**CHAVES, 'ANTHROPIC_API_KEY': '', 'BRASILEIRAO_IA_PROVEDOR': 'simples'}), \
             patch('src.agente.atualizacao.rodar_pipeline', return_value=(True, 'ok')) as rodar:
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            next(b for b in app.button if b.label == 'Atualizar dados históricos').click().run()
            self.assertIn('Atualizar dados históricos · temporada 2026?', ' '.join(m.value for m in app.markdown))
            next(b for b in app.button if b.label == 'Confirmar e rodar').click().run()
            self.assertEqual(rodar.call_args.args[2], 'historico')
