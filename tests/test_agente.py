from unittest import TestCase
from unittest.mock import MagicMock
from tests.test_app import fixture
from src.agente.dados import DadosBrasileirao
from src.agente.agente import responder, responder_offline, criar_ferramentas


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
        ferramentas = {f.to_dict()['name']: f for f in criar_ferramentas(dados(), passos)}
        self.assertIn('"chance_pct": 80.0', ferramentas['ranking_de_chances'].call({'metrica': 'titulo', 'limite': 1}))
        self.assertIn('erro', ferramentas['resumo_do_time'].call({'time': 'Zzz'}))
        self.assertEqual([p.ok for p in passos], [True, False])

    def test_com_cliente(self):
        final = MagicMock(stop_reason='end_turn', content=[MagicMock(type='text', text='Resposta do Claude')])
        cliente = MagicMock()
        cliente.beta.messages.tool_runner.return_value.until_done.return_value = final
        r = responder('quem lidera?', dados(), cliente=cliente)
        self.assertEqual(r.texto, 'Resposta do Claude')
        self.assertTrue(r.via_ia)
        kwargs = cliente.beta.messages.tool_runner.call_args.kwargs
        self.assertEqual(kwargs['messages'][-1], {'role': 'user', 'content': 'quem lidera?'})
