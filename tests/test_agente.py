from unittest import TestCase
from unittest.mock import MagicMock, patch
from tests.test_app import fixture
from src.agente.dados import DadosBrasileirao
from src.agente.agente import responder, responder_offline, criar_ferramentas, executar


def dados():
    _, t = fixture()
    limpo = {k: v.drop(columns=['id', 'execucao_id']) for k, v in t.items()}
    return DadosBrasileirao(limpo['classificacao_atual'], limpo['probabilidades_times'],
                            limpo['probabilidades_posicao'], limpo['probabilidades_jogos'])


class AgenteTests(TestCase):
    def test_nomes_de_time(self):
        d = dados()
        self.assertEqual(d.encontrar_time(' a '), 'A')
        self.assertIsNone(d.encontrar_time('Zzz'))
        self.assertEqual(d.times_no_texto('jogo B x A hoje'), ['B', 'A'])

    def test_consultas(self):
        d = dados()
        jogo = d.prever_jogo('A', 'B')
        self.assertTrue(jogo['encontrado'])
        self.assertEqual((jogo['mandante'], jogo['vitoria_visitante_pct']), ('B', 50.0))
        self.assertEqual(d.ranking('titulo', 1)[0]['time'], 'A')
        self.assertEqual(d.chance_na_posicao('B', 2)['chance_pct'], 80.0)
        with self.assertRaises(ValueError):
            d.resumo_time('Zzz')

    def test_offline(self):
        d = dados()
        self.assertIn('Vitória do B', responder_offline('B x A', d).texto)
        self.assertIn('Classificação', responder_offline('tabela atual', d).texto)
        self.assertFalse(responder_offline('oi', d).passos)

    def test_ferramentas_so_leem(self):
        passos = []
        ferramentas = criar_ferramentas(dados())
        self.assertIn('"chance_pct": 80.0', executar(ferramentas, 'ranking_de_chances', {'metrica': 'titulo', 'limite': 1}, passos))
        self.assertIn('erro', executar(ferramentas, 'resumo_do_time', {'time': 'Zzz'}, passos))
        self.assertIn('erro', executar(ferramentas, 'nao_existe', {}, passos))
        self.assertEqual([p.ok for p in passos], [True, False, False])

    def test_com_claude(self):
        uso = MagicMock(type='tool_use', id='t1', input={'metrica': 'titulo', 'limite': 1})
        uso.name = 'ranking_de_chances'
        primeira = MagicMock(stop_reason='tool_use', content=[uso])
        final = MagicMock(stop_reason='end_turn', content=[MagicMock(type='text', text='Resposta do Claude')])
        cliente = MagicMock()
        cliente.beta.messages.create.side_effect = [primeira, final]
        r = responder('quem lidera?', dados(), cliente=cliente)
        self.assertEqual(r.texto, 'Resposta do Claude')
        self.assertEqual([p.ferramenta for p in r.passos], ['ranking_de_chances'])
        segunda = cliente.beta.messages.create.call_args_list[1].kwargs['messages']
        self.assertEqual(segunda[-1]['content'][0]['tool_use_id'], 't1')


def resposta_http(mensagem, status=200):
    r = MagicMock(status_code=status, ok=status < 400)
    r.json.return_value = {'message': mensagem}
    return r


class OllamaTests(TestCase):
    def test_loop_de_ferramentas(self):
        chamada = {'function': {'name': 'analisar_confronto', 'arguments': {'time_a': 'B', 'time_b': 'A'}}}
        respostas = [resposta_http({'role': 'assistant', 'content': '', 'tool_calls': [chamada]}),
                     resposta_http({'role': 'assistant', 'content': '<think>x</think>Segundo o modelo, **50,0%**.'})]
        with patch.dict('os.environ', {'BRASILEIRAO_IA_PROVEDOR': 'ollama'}), \
             patch('requests.post', side_effect=respostas) as post:
            r = responder('B x A?', dados())
        self.assertEqual(r.texto, 'Segundo o modelo, **50,0%**.')
        self.assertTrue(r.via_ia)
        self.assertEqual([p.ferramenta for p in r.passos], ['analisar_confronto'])
        primeira = post.call_args_list[0].kwargs['json']
        self.assertEqual(primeira['model'], 'qwen3:4b')
        self.assertIn('analisar_confronto', [t['function']['name'] for t in primeira['tools']])
        devolvida = post.call_args_list[1].kwargs['json']['messages'][-1]
        self.assertEqual((devolvida['role'], devolvida['tool_name']), ('tool', 'analisar_confronto'))
        self.assertIn('vitoria_mandante_pct', devolvida['content'])

    def test_sem_ollama_cai_no_modo_simples(self):
        import requests
        with patch.dict('os.environ', {'BRASILEIRAO_IA_PROVEDOR': 'ollama'}), \
             patch('requests.post', side_effect=requests.ConnectionError()):
            r = responder('B x A', dados())
        self.assertFalse(r.via_ia)
        self.assertIn('Ollama não está rodando', r.texto)
        self.assertIn('Vitória do B', r.texto)

    def test_modelo_nao_baixado(self):
        with patch.dict('os.environ', {'BRASILEIRAO_IA_PROVEDOR': 'ollama'}), \
             patch('requests.post', return_value=resposta_http({}, status=404)):
            r = responder('tabela atual', dados())
        self.assertIn('ollama pull qwen3:4b', r.texto)

    def test_provedor_simples_e_claude_sem_chave(self):
        with patch.dict('os.environ', {'BRASILEIRAO_IA_PROVEDOR': 'claude', 'ANTHROPIC_API_KEY': '', 'ANTHROPIC_AUTH_TOKEN': ''}), \
             patch('requests.post') as post:
            self.assertFalse(responder('tabela atual', dados()).via_ia)
        post.assert_not_called()
