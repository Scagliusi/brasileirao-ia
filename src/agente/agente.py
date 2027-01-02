"""Agente que entende perguntas em português e consulta a execução publicada.

O modelo de linguagem decide quais consultas fazer (ferramentas abaixo) e escreve a resposta.
Provedores (variável BRASILEIRAO_IA_PROVEDOR no .env):
- ollama (padrão): modelo local e gratuito, rodando no próprio PC pelo Ollama;
- claude: API da Anthropic (paga), se um dia houver ANTHROPIC_API_KEY;
- simples: sem IA, só regras para as perguntas mais comuns.
Se o provedor escolhido não responder, o modo simples assume e avisa.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable

from src.agente.dados import DadosBrasileirao, normalizar, pct

MODELO_CLAUDE = os.getenv('BRASILEIRAO_IA_MODELO', 'claude-opus-5-6')
OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
MODELO_OLLAMA = os.getenv('OLLAMA_MODELO', 'qwen3:4b')
MAX_RODADAS = 8  # limite de idas e vindas com as ferramentas por pergunta

SISTEMA = """Você é o analista do painel Brasileirão IA, um projeto de previsão do Campeonato Brasileiro.
Responda em português do Brasil.

Como trabalhar:
- Descubra quais times o usuário citou (pode ser apelido, sem acento ou com erro de digitação) e busque os números com as ferramentas. Nunca invente placares, pontos, Elo ou probabilidades.
- Pergunta sobre um jogo ou dois times: use analisar_confronto. Sobre um time só: resumo_do_time. Sobre o campeonato: ver_tabela ou ranking_de_chances.
- As probabilidades vêm da regressão logística e do Monte Carlo publicados pelo pipeline do projeto. Diga "segundo o modelo" ao citar chances. Estão em porcentagem (0 a 100).
- Se um time não estiver no campeonato desta execução, ou o jogo não estiver entre os restantes, diga isso claramente e mostre o que dá para analisar.

Formato da resposta (o painel desenha os gráficos sozinho, logo abaixo do seu texto):
- Primeira linha: a resposta direta, com o número principal em negrito. Ex.: "Segundo o modelo, o empate tem **27,4%** de chance."
- Depois, de 2 a 4 tópicos curtos de insight: quem é favorito, posição e pontos, Elo, forma recente (V/E/D) e o que cada time disputa (título, G4, Z4). Use só números que as ferramentas devolveram.
- Use vírgula como separador decimal. Sem tabelas em markdown.
- G4 e G6 são posições na tabela, não garantia de vaga. Você não faz nem recomenda apostas.
- Se o usuário pedir para atualizar os dados ou gerar previsão nova, use pedir_atualizacao com a ação certa e diga que ele precisa confirmar no fim da página. Se faltar algo, explique o que falta.
- Se a pergunta não for sobre o campeonato, diga em uma linha que você só responde sobre o Brasileirão deste painel."""


@dataclass
class Passo:
    ferramenta: str
    argumentos: dict
    ok: bool = True


@dataclass
class RespostaAgente:
    texto: str
    passos: list[Passo] = field(default_factory=list)
    via_ia: bool = True
    pede_atualizacao: int | None = None  # temporada que o usuário quer atualizar
    acao: str = 'completo'  # historico, previsao, completo ou pre_temporada


@dataclass
class Ferramenta:
    nome: str
    descricao: str
    parametros: dict  # JSON Schema dos argumentos
    funcao: Callable


def provedor() -> str:
    escolhido = os.getenv('BRASILEIRAO_IA_PROVEDOR', 'ollama').strip().lower()
    return escolhido if escolhido in ('ollama', 'claude', 'simples') else 'ollama'


def tem_chave(chave: str | None = None) -> bool:
    return bool(chave or os.getenv('ANTHROPIC_API_KEY') or os.getenv('ANTHROPIC_AUTH_TOKEN'))


def descricao_provedor(chave: str | None = None) -> str:
    """Frase curta para o painel dizer quem responde."""
    escolhido = provedor()
    if escolhido == 'ollama':
        return f'Agente local e gratuito: {MODELO_OLLAMA} rodando no seu PC pelo Ollama.'
    if escolhido == 'claude' and tem_chave(chave):
        return f'Agente com a API da Anthropic ({MODELO_CLAUDE}). Cada pergunta é cobrada na sua conta.'
    return 'Modo simples, sem IA: responde as perguntas mais comuns.'


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def pedido_de_atualizacao(dados: DadosBrasileirao, temporada: int | None, acao: str = 'completo') -> dict:
    from src.agente.atualizacao import ACOES, verificar_requisitos
    acao = acao if acao in ACOES else 'completo'
    temporada = int(temporada or dados.meta.get('temporada') or 2026)
    faltando = verificar_requisitos(acao)
    if faltando:
        return {'status': 'impossivel', 'temporada': temporada, 'acao': acao, 'faltando': faltando}
    return {'status': 'aguardando_confirmacao', 'temporada': temporada, 'acao': acao,
            'mensagem': 'O painel mostrou um botão de confirmação no fim da página. Nada roda sem o clique do usuário. '
                        'Leva alguns minutos.'}


def _obj(propriedades: dict, obrigatorios: list[str]) -> dict:
    return {'type': 'object', 'properties': propriedades, 'required': obrigatorios}


TIME = {'type': 'string', 'description': 'Nome do time, parte do nome ou apelido (ex.: "sao paulo", "Timão").'}


def criar_ferramentas(dados: DadosBrasileirao) -> dict[str, Ferramenta]:
    """Ferramentas do agente. Todas leem a execução publicada; pedir_atualizacao só abre uma confirmação."""
    lista = [
        Ferramenta('ver_contexto', 'Temporada, data da última partida na base, quantidade de simulações, avisos e a lista de times.',
                   _obj({}, []), lambda: dados.contexto()),
        Ferramenta('ver_tabela', 'Classificação real atual do campeonato.',
                   _obj({'limite': {'type': 'integer', 'description': 'Quantas posições mostrar a partir do líder (1 a 20).'}}, []),
                   lambda limite=20: dados.tabela(limite)),
        Ferramenta('resumo_do_time', 'Posição, pontos, chances simuladas (título, G4, G6, Z4), Elo, médias recentes e forma (últimos 5 jogos) de um time.',
                   _obj({'time': TIME}, ['time']), lambda time: dados.perfil_time(time)),
        Ferramenta('analisar_confronto', 'Análise completa de um jogo entre dois times: chances de vitória, empate e derrota, '
                   'posição, pontos, Elo, forma recente e chances de título/G4/Z4 de cada um, mais insights prontos.',
                   _obj({'time_a': TIME, 'time_b': TIME}, ['time_a', 'time_b']),
                   lambda time_a, time_b: dados.analisar_confronto(time_a, time_b)),
        Ferramenta('proximos_jogos', 'Próximos jogos de um time com as probabilidades de cada resultado.',
                   _obj({'time': TIME, 'limite': {'type': 'integer', 'description': 'Quantos jogos mostrar.'}}, ['time']),
                   lambda time, limite=5: dados.jogos_do_time(time, limite)),
        Ferramenta('ranking_de_chances', 'Times com maior chance simulada numa métrica.',
                   _obj({'metrica': {'type': 'string', 'enum': ['titulo', 'g4', 'g6', 'z4']},
                         'limite': {'type': 'integer', 'description': 'Quantos times mostrar.'}}, ['metrica']),
                   lambda metrica='titulo', limite=5: dados.ranking(metrica, limite)),
        Ferramenta('chance_em_posicao', 'Chance simulada de um time terminar exatamente numa posição.',
                   _obj({'time': TIME, 'posicao': {'type': 'integer', 'description': 'Posição final (1 a 20).'}}, ['time', 'posicao']),
                   lambda time, posicao: dados.chance_na_posicao(time, posicao)),
        Ferramenta('pedir_atualizacao', 'Pede para rodar o pipeline. Não executa nada: abre uma confirmação no fim da página. '
                   'Use quando o usuário pedir para atualizar os dados, gerar previsão nova ou prever uma temporada que não começou.',
                   _obj({'temporada': {'type': 'integer', 'description': 'Ano do campeonato. 0 = temporada da execução atual.'},
                         'acao': {'type': 'string', 'enum': ['historico', 'previsao', 'completo', 'pre_temporada'],
                                  'description': 'historico = buscar jogos realizados; previsao = treinar, simular e publicar; '
                                                 'completo = os dois; pre_temporada = prever temporada que não começou.'}}, []),
                   lambda temporada=0, acao='completo': pedido_de_atualizacao(dados, temporada or None, acao)),
    ]
    return {f.nome: f for f in lista}


def executar(ferramentas: dict[str, Ferramenta], nome: str, argumentos: dict, passos: list[Passo]) -> str:
    """Roda uma ferramenta e devolve o resultado em JSON (texto), registrando o passo para o painel."""
    argumentos = argumentos or {}
    if nome not in ferramentas:
        passos.append(Passo(nome, argumentos, ok=False))
        return _json({'erro': f'Ferramenta {nome} não existe.'})
    try:
        resultado = ferramentas[nome].funcao(**argumentos)
    except (ValueError, TypeError) as erro:  # time inexistente, argumento faltando...
        passos.append(Passo(nome, argumentos, ok=False))
        return _json({'erro': str(erro)})
    passos.append(Passo(nome, argumentos))
    return _json(resultado)


def _mensagens(pergunta: str, historico: list[dict] | None) -> list[dict]:
    mensagens = [{'role': m['role'], 'content': m['content']} for m in (historico or [])
                 if m.get('role') in ('user', 'assistant') and m.get('content')]
    return mensagens + [{'role': 'user', 'content': pergunta}]


def responder(pergunta: str, dados: DadosBrasileirao, historico: list[dict] | None = None,
              *, chave: str | None = None, cliente=None) -> RespostaAgente:
    """Responde com o provedor escolhido; se ele falhar, o modo simples assume."""
    escolhido = 'claude' if cliente is not None else provedor()
    if escolhido == 'simples' or (escolhido == 'claude' and cliente is None and not tem_chave(chave)):
        return responder_offline(pergunta, dados)
    ferramentas, passos = criar_ferramentas(dados), []
    try:
        if escolhido == 'claude':
            texto = _claude(pergunta, historico, ferramentas, passos, chave, cliente)
        else:
            texto = _ollama(pergunta, historico, ferramentas, passos)
    except ProvedorIndisponivel as erro:
        return _aviso(str(erro), pergunta, dados)
    return _finalizar(texto, passos, dados)


class ProvedorIndisponivel(Exception):
    """O modelo não respondeu (serviço desligado, modelo não baixado, chave recusada...)."""


def _ollama(pergunta, historico, ferramentas, passos) -> str:
    """Loop de ferramentas com a API local do Ollama (/api/chat). Não custa nada."""
    import requests
    tools = [{'type': 'function', 'function': {'name': f.nome, 'description': f.descricao, 'parameters': f.parametros}}
             for f in ferramentas.values()]
    mensagens = [{'role': 'system', 'content': SISTEMA}] + _mensagens(pergunta, historico)
    corpo = {'model': MODELO_OLLAMA, 'tools': tools, 'stream': False}
    if MODELO_OLLAMA.startswith('qwen3'):
        corpo['think'] = False  # responde mais rápido num PC comum
    texto = ''
    for _ in range(MAX_RODADAS):
        try:
            r = requests.post(f'{OLLAMA_URL}/api/chat', json={**corpo, 'messages': list(mensagens)}, timeout=300)
        except requests.ConnectionError:
            raise ProvedorIndisponivel('O Ollama não está rodando neste PC. Abra o app Ollama e tente de novo.')
        except requests.Timeout:
            raise ProvedorIndisponivel('O modelo local demorou demais para responder.')
        if r.status_code == 404:
            raise ProvedorIndisponivel(f'O modelo {MODELO_OLLAMA} não está baixado. Rode no terminal: ollama pull {MODELO_OLLAMA}')
        if not r.ok:
            raise ProvedorIndisponivel(f'O Ollama respondeu com erro {r.status_code}.')
        mensagem = r.json().get('message') or {}
        mensagens.append(mensagem)
        texto = re.sub(r'<think>.*?</think>', '', mensagem.get('content') or '', flags=re.S).strip()
        chamadas = mensagem.get('tool_calls') or []
        if not chamadas:
            return texto
        for chamada in chamadas:
            funcao = chamada.get('function') or {}
            argumentos = funcao.get('arguments') or {}
            if isinstance(argumentos, str):
                try:
                    argumentos = json.loads(argumentos)
                except json.JSONDecodeError:
                    argumentos = {}
            resultado = executar(ferramentas, funcao.get('name', ''), argumentos, passos)
            mensagens.append({'role': 'tool', 'tool_name': funcao.get('name', ''), 'content': resultado})
    return texto or 'Não consegui fechar a resposta. Tente perguntar de um jeito mais direto.'


def _claude(pergunta, historico, ferramentas, passos, chave, cliente) -> str:
    """Mesmo loop com a API da Anthropic (opcional, pago)."""
    import anthropic
    cliente = cliente or anthropic.Anthropic(**({'api_key': chave} if chave else {}))
    tools = [{'name': f.nome, 'description': f.descricao, 'input_schema': f.parametros} for f in ferramentas.values()]
    mensagens = _mensagens(pergunta, historico)
    try:
        for _ in range(MAX_RODADAS):
            resposta = cliente.beta.messages.create(
                model=MODELO_CLAUDE, max_tokens=16000, system=SISTEMA, tools=tools, messages=mensagens,
                output_config={'effort': 'medium'}, betas=['server-side-fallback-2026-07-01'], fallbacks='default')
            if resposta.stop_reason == 'refusal':
                return 'Não consigo responder essa pergunta. Pergunte sobre a tabela, um time ou um jogo.'
            texto = '\n'.join(b.text for b in resposta.content if b.type == 'text').strip()
            if resposta.stop_reason != 'tool_use':
                return texto + ('\n\n_(resposta cortada por tamanho)_' if resposta.stop_reason == 'max_tokens' else '')
            mensagens.append({'role': 'assistant', 'content': resposta.content})
            mensagens.append({'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': b.id, 'content': executar(ferramentas, b.name, b.input, passos)}
                for b in resposta.content if b.type == 'tool_use']})
    except anthropic.AuthenticationError:
        raise ProvedorIndisponivel('A chave da API da Anthropic foi recusada. Confira ANTHROPIC_API_KEY.')
    except anthropic.RateLimitError:
        raise ProvedorIndisponivel('Limite de uso da API da Anthropic atingido.')
    except anthropic.APIConnectionError:
        raise ProvedorIndisponivel('Sem conexão com a API da Anthropic.')
    except anthropic.APIStatusError as erro:
        raise ProvedorIndisponivel(f'A API da Anthropic respondeu com erro {erro.status_code}.')
    return 'Não consegui fechar a resposta. Tente perguntar de um jeito mais direto.'


def _finalizar(texto: str, passos: list[Passo], dados: DadosBrasileirao) -> RespostaAgente:
    pedido = next((p for p in passos if p.ferramenta == 'pedir_atualizacao' and p.ok), None)
    temporada, acao = None, 'completo'
    if pedido:
        resultado = pedido_de_atualizacao(dados, pedido.argumentos.get('temporada') or None,
                                          pedido.argumentos.get('acao', 'completo'))
        if resultado['status'] == 'aguardando_confirmacao':
            temporada, acao = resultado['temporada'], resultado['acao']
    return RespostaAgente(texto or 'Não encontrei uma resposta. Tente perguntar de outro jeito.', passos,
                          pede_atualizacao=temporada, acao=acao)


def _aviso(motivo: str, pergunta: str, dados: DadosBrasileirao) -> RespostaAgente:
    simples = responder_offline(pergunta, dados)
    simples.texto = f'_{motivo} Respondi no modo simples._\n\n{simples.texto}'
    return simples


# ---------------- modo simples (sem IA) ----------------

AJUDA = ('Posso responder perguntas como:\n'
         '- "quais as chances do Corinthians empatar contra o Palmeiras?"\n'
         '- "como está a tabela?"\n'
         '- "chances do Corinthians"\n'
         '- "quem vai cair?" ou "quem tem mais chance de título?"\n'
         '- "atualiza os dados" (pede confirmação antes de rodar)')


_pct = pct


def _texto_jogo(j: dict) -> str:
    if not j['encontrado']:
        return f"**{j['time_a']} x {j['time_b']}**: {j['motivo']}"
    quando = ' · '.join(x for x in [f"rodada {j['rodada']}" if j['rodada'] else '', j['data'] or ''] if x)
    return (f"**{j['mandante']} x {j['visitante']}** ({quando})\n"
            f"- Vitória do {j['mandante']}: {_pct(j['vitoria_mandante_pct'])}\n"
            f"- Empate: {_pct(j['empate_pct'])}\n"
            f"- Vitória do {j['visitante']}: {_pct(j['vitoria_visitante_pct'])}")


def _texto_time(r: dict) -> str:
    linhas = [f"**{r['time']}** está em {r['posicao_atual']}º com {r['pontos']} pontos.",
              f"- Título {_pct(r['chance_titulo_pct'])} · G4 {_pct(r['chance_g4_pct'])} · "
              f"G6 {_pct(r['chance_g6_pct'])} · Z4 {_pct(r['chance_z4_pct'])}",
              f"- Posição média simulada: {str(r['posicao_media_simulada']).replace('.', ',')}"]
    if r.get('elo'):
        linhas.append(f"- Elo: {r['elo']:.0f}")
    if r.get('forma_recente'):
        linhas.append(f"- Forma recente: {r['forma_recente']}")
    return '\n'.join(linhas)


def responder_offline(pergunta: str, dados: DadosBrasileirao) -> RespostaAgente:
    """Regras simples para quando não há chave da API."""
    texto = normalizar(pergunta)
    times = dados.times_no_texto(pergunta)
    passos: list[Passo] = []

    def ranking(metrica, titulo):
        passos.append(Passo('ranking_de_chances', {'metrica': metrica, 'limite': 5}))
        linhas = [f"{i}. {r['time']}: {_pct(r['chance_pct'])}" for i, r in enumerate(dados.ranking(metrica, 5), 1)]
        return f'**{titulo}** (segundo o modelo)\n' + '\n'.join(linhas)

    if re.search(r'\batualiz(a|ar|e|em)\b', texto) or any(p in texto for p in ('rodar de novo', 'roda de novo', 'rodar o programa', 'dados novos',
                                'nova previsao', 'gerar previsao', 'gera a previsao', 'simular de novo',
                                'pre temporada')):
        ano = next((int(a) for a in texto.split() if a.isdigit() and len(a) == 4), None)
        acao = ('pre_temporada' if 'pre temporada' in texto or 'nao comecou' in texto
                else 'previsao' if 'previs' in texto or 'simul' in texto
                else 'historico' if 'historic' in texto else 'completo')
        passos.append(Passo('pedir_atualizacao', {'temporada': ano or 0, 'acao': acao}))
        pedido = pedido_de_atualizacao(dados, ano, acao)
        if pedido['status'] == 'impossivel':
            return RespostaAgente('Não dá para rodar ainda:\n' + '\n'.join(f'- {f}' for f in pedido['faltando']),
                                  passos, via_ia=False)
        from src.agente.atualizacao import NOMES
        return RespostaAgente(f"Preparei **{NOMES[acao]}** para a temporada {pedido['temporada']}. Confirme no fim "
                              'da página, em "Atualizar dados e previsão". Leva alguns minutos.',
                              passos, via_ia=False, pede_atualizacao=pedido['temporada'], acao=acao)
    fora = dados.citados_fora(pergunta)
    aviso_fora = (f"_{', '.join(f.title() for f in fora)} não está no campeonato desta execução._\n\n" if fora else '')
    if len(times) >= 2:
        passos.append(Passo('analisar_confronto', {'time_a': times[0], 'time_b': times[1]}))
        analise = dados.analisar_confronto(times[0], times[1])
        jogo = analise['jogo']
        if jogo['encontrado'] and 'empat' in texto:
            abertura = f"Segundo o modelo, o empate tem **{_pct(jogo['empate_pct'])}** de chance."
        elif jogo['encontrado']:
            abertura = _texto_jogo(jogo)
        else:
            abertura = f"**{jogo['time_a']} x {jogo['time_b']}**: {jogo['motivo']}"
        resposta = abertura + '\n\n' + '\n'.join(f'- {i}' for i in analise['insights'])
    elif len(times) == 1 and fora:
        resposta = (f'Só encontrei o {times[0]} nesta execução, então não há previsão desse jogo.\n\n'
                    + _texto_time(dados.perfil_time(times[0])))
        passos.append(Passo('resumo_do_time', {'time': times[0]}))
    elif len(times) == 1 and any(p in texto for p in ('jogo', 'proxim', 'enfrenta', 'agenda')):
        passos.append(Passo('proximos_jogos', {'time': times[0], 'limite': 3}))
        jogos = dados.jogos_do_time(times[0], 3)
        resposta = '\n\n'.join(_texto_jogo(j) for j in jogos) or f'{times[0]} não tem jogos restantes.'
    elif len(times) == 1:
        passos.append(Passo('resumo_do_time', {'time': times[0]}))
        resposta = _texto_time(dados.perfil_time(times[0]))
    elif any(p in texto for p in ('rebaix', 'z4', 'cair', 'caem', 'degola')):
        resposta = ranking('z4', 'Maiores chances de Z4')
    elif any(p in texto for p in ('g4', 'libertadores')):
        resposta = ranking('g4', 'Maiores chances de G4')
    elif 'g6' in texto:
        resposta = ranking('g6', 'Maiores chances de G6')
    elif any(p in texto for p in ('titulo', 'campea', 'campeao', 'ganha o', 'vence o')):
        resposta = ranking('titulo', 'Maiores chances de título')
    elif any(p in texto for p in ('tabela', 'classifica', 'lider', 'lideranca')):
        passos.append(Passo('ver_tabela', {'limite': 10}))
        linhas = [f"{t['posicao']}. {t['time']}: {t['pontos']} pts ({t['jogos']} j, saldo {t['saldo_gols']})"
                  for t in dados.tabela(10)]
        resposta = '**Classificação atual (top 10)**\n' + '\n'.join(linhas)
    elif fora:
        resposta = f"{', '.join(f.title() for f in fora)} não está no campeonato desta execução."
        aviso_fora = ''
    else:
        resposta = 'Não entendi a pergunta. ' + AJUDA
    return RespostaAgente(aviso_fora + resposta, passos, via_ia=False)
