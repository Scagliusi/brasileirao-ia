"""Agente que entende perguntas em português e consulta a execução publicada.

O Claude decide quais consultas fazer (ferramentas abaixo) e responde em texto.
Sem chave da API, um interpretador simples responde as perguntas mais comuns.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from src.agente.dados import DadosBrasileirao, normalizar, pct

MODELO = os.getenv('BRASILEIRAO_IA_MODELO', 'claude-opus-5-6')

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
    acao: str = 'completo'  # historico, previsao ou completo


def tem_chave(chave: str | None = None) -> bool:
    return bool(chave or os.getenv('ANTHROPIC_API_KEY') or os.getenv('ANTHROPIC_AUTH_TOKEN'))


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


def criar_ferramentas(dados: DadosBrasileirao, passos: list[Passo]):
    """Ferramentas do agente. Só a de atualização pede para rodar algo, e ela espera o clique do usuário."""
    from anthropic import beta_tool

    def registrar(nome, args, funcao):
        try:
            resultado = funcao()
            passos.append(Passo(nome, args))
            return _json(resultado)
        except ValueError as erro:  # time inexistente, métrica inválida...
            passos.append(Passo(nome, args, ok=False))
            return _json({'erro': str(erro)})

    @beta_tool
    def ver_contexto() -> str:
        """Mostra temporada, data da última partida na base, quantidade de simulações, avisos e a lista de times."""
        return registrar('ver_contexto', {}, dados.contexto)

    @beta_tool
    def ver_tabela(limite: int = 20) -> str:
        """Classificação real atual do campeonato.

        Args:
            limite: Quantas posições mostrar a partir do líder (1 a 20).
        """
        return registrar('ver_tabela', {'limite': limite}, lambda: dados.tabela(limite))

    @beta_tool
    def resumo_do_time(time: str) -> str:
        """Posição, pontos, chances simuladas (título, G4, G6, Z4), Elo, médias recentes e forma (últimos 5 jogos) de um time.

        Args:
            time: Nome do time, pode ser parcial ou sem acento (ex.: "sao paulo").
        """
        return registrar('resumo_do_time', {'time': time}, lambda: dados.perfil_time(time))

    @beta_tool
    def prever_jogo(time_a: str, time_b: str) -> str:
        """Probabilidades de vitória, empate e derrota de um confronto entre os jogos restantes.

        Args:
            time_a: Primeiro time citado.
            time_b: Segundo time citado.
        """
        return registrar('prever_jogo', {'time_a': time_a, 'time_b': time_b},
                         lambda: dados.prever_jogo(time_a, time_b))

    @beta_tool
    def analisar_confronto(time_a: str, time_b: str) -> str:
        """Análise completa de um jogo entre dois times: chances de vitória, empate e derrota,
        posição, pontos, Elo, forma recente e chances de título/G4/Z4 de cada um, mais insights prontos.

        Args:
            time_a: Primeiro time citado (nome, parte do nome ou apelido).
            time_b: Segundo time citado.
        """
        return registrar('analisar_confronto', {'time_a': time_a, 'time_b': time_b},
                         lambda: dados.analisar_confronto(time_a, time_b))

    @beta_tool
    def proximos_jogos(time: str, limite: int = 5) -> str:
        """Próximos jogos de um time com as probabilidades de cada resultado.

        Args:
            time: Nome do time.
            limite: Quantos jogos mostrar.
        """
        return registrar('proximos_jogos', {'time': time, 'limite': limite},
                         lambda: dados.jogos_do_time(time, limite))

    @beta_tool
    def ranking_de_chances(metrica: str = 'titulo', limite: int = 5) -> str:
        """Times com maior chance simulada numa métrica.

        Args:
            metrica: Uma destas: titulo, g4, g6, z4.
            limite: Quantos times mostrar.
        """
        return registrar('ranking_de_chances', {'metrica': metrica, 'limite': limite},
                         lambda: dados.ranking(metrica, limite))

    @beta_tool
    def chance_em_posicao(time: str, posicao: int) -> str:
        """Chance simulada de um time terminar exatamente numa posição.

        Args:
            time: Nome do time.
            posicao: Posição final (1 a 20).
        """
        return registrar('chance_em_posicao', {'time': time, 'posicao': posicao},
                         lambda: dados.chance_na_posicao(time, posicao))

    @beta_tool
    def pedir_atualizacao(temporada: int = 0, acao: str = 'completo') -> str:
        """Pede para rodar o pipeline. Não executa nada sozinha: mostra um botão de confirmação no fim da página.

        Use quando o usuário pedir para atualizar os dados, gerar uma previsão nova ou rodar o programa de novo.

        Args:
            temporada: Ano do campeonato (ex.: 2027). Use 0 para a temporada da execução atual.
            acao: "historico" (buscar jogos já realizados na API e tratar), "previsao" (treinar, simular e publicar),
                "completo" (os dois) ou "pre_temporada" (prever uma temporada que ainda não começou, a partir do fim da anterior).
        """
        return registrar('pedir_atualizacao', {'temporada': temporada, 'acao': acao},
                         lambda: pedido_de_atualizacao(dados, temporada or None, acao))

    return [ver_contexto, ver_tabela, resumo_do_time, analisar_confronto, prever_jogo,
            proximos_jogos, ranking_de_chances, chance_em_posicao, pedir_atualizacao]


def responder(pergunta: str, dados: DadosBrasileirao, historico: list[dict] | None = None,
              *, chave: str | None = None, cliente=None) -> RespostaAgente:
    """Responde com o Claude; sem chave (ou se a API falhar), usa o modo simples."""
    if cliente is None and not tem_chave(chave):
        return responder_offline(pergunta, dados)
    import anthropic

    cliente = cliente or anthropic.Anthropic(**({'api_key': chave} if chave else {}))
    passos: list[Passo] = []
    mensagens = [{'role': m['role'], 'content': m['content']} for m in (historico or [])
                 if m.get('role') in ('user', 'assistant') and m.get('content')]
    mensagens.append({'role': 'user', 'content': pergunta})
    try:
        runner = cliente.beta.messages.tool_runner(
            model=MODELO,
            max_tokens=16000,
            system=SISTEMA,
            tools=criar_ferramentas(dados, passos),
            messages=mensagens,
            output_config={'effort': 'medium'},
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default',
            max_iterations=8,
        )
        final = runner.until_done()
    except anthropic.AuthenticationError:
        return _aviso('A chave da API da Anthropic foi recusada. Confira ANTHROPIC_API_KEY.', pergunta, dados)
    except anthropic.RateLimitError:
        return _aviso('Limite de uso da API atingido. Tente de novo em instantes.', pergunta, dados)
    except anthropic.APIConnectionError:
        return _aviso('Sem conexão com a API da Anthropic.', pergunta, dados)
    except anthropic.APIStatusError as erro:
        return _aviso(f'A API da Anthropic respondeu com erro {erro.status_code}.', pergunta, dados)

    if final.stop_reason == 'refusal':
        return RespostaAgente('Não consigo responder essa pergunta. Pergunte sobre a tabela, um time ou um jogo.', passos)
    texto = '\n'.join(b.text for b in final.content if b.type == 'text').strip()
    if final.stop_reason == 'max_tokens':
        texto += '\n\n_(resposta cortada por tamanho)_'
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
