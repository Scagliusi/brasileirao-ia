# Como funciona

## Etapas do pipeline

Cada etapa pode rodar sozinha (`python pipeline.py <etapa>`):

| Etapa | O que faz |
|---|---|
| `atualizar` | Lê o CSV histórico e a API, padroniza nomes e datas, calcula as features e o estado atual de cada time |
| `pre-temporada` | Prepara uma temporada que ainda não começou a partir do fim da anterior (veja abaixo) |
| `treinar` | Treina a regressão logística. Se os dados e o código não mudaram, reaproveita o modelo salvo |
| `simular` | Roda o Monte Carlo a partir da tabela real e calcula as chances de cada jogo restante |
| `salvar` | Grava tudo no PostgreSQL numa única transação |
| `preparar-banco` | Cria as tabelas de resultado que faltarem, sem apagar nada |
| `completo` | Todas as etapas acima em sequência |

O modelo e os resultados ficam em `artifacts/`. A resposta da API fica em `artifacts/api/`, sem a chave. Se o código em `src/` mudar, o `treinar` roda de novo antes de simular.

Publicar a mesma execução duas vezes devolve o mesmo ID, sem duplicar linhas. Execuções antigas não são apagadas.

## Modelo

- Regressão logística com `C=0.01` e `max_iter=1000`, treinada com jogos desde 2012.
- 27 features por jogo: Elo sazonal (K=18, volta 25% para a média a cada temporada) e médias EWM (span=5) de pontos, gols, gols sofridos e vitórias, gerais e por mando.
- Ainda não calculo uma métrica de validação na publicação, então `log_loss_validacao` fica vazio.

## Monte Carlo

- Cada temporada simulada começa da tabela real de hoje.
- Para cada jogo, o modelo dá as chances de vitória, empate e derrota, sorteio o resultado e depois o placar.
- Depois de cada jogo, atualizo pontos, médias e Elo, como aconteceria de verdade.
- A simulação em lote (`src/simulation/lote.py`) roda todas as temporadas ao mesmo tempo com NumPy, com as mesmas fórmulas da versão original (`monte_carlo.py`). Com uma temporada só, as duas dão o mesmo resultado.
- A seed torna o resultado reproduzível para a mesma quantidade de simulações.

## Pré-temporada (temporada que ainda não começou)

O fluxo normal simula o resto de uma temporada em andamento, a partir da tabela real. Antes do primeiro jogo não há tabela, então `python pipeline.py pre-temporada --temporada 2027` monta o ponto de partida assim:

- tabela zerada para os 20 times da temporada nova;
- médias recentes (EWM) e Elo como terminaram na temporada anterior;
- Elo puxado 25% de volta para 1500, a mesma regra de virada de temporada do `calcula_elo_atual` (alpha 0,75);
- times que subiram da Série B começam com a média dos 4 rebaixados da temporada anterior.

O calendário vem da API quando já tiver saído. Se ainda não saiu, crie `src/data/times_2027.txt` com os 20 times, um por linha, escritos como aparecem nos dados (ex.: `EC Bahia`). Aí os jogos são montados em turno e returno com datas fictícias.

Depois disso, `treinar`, `simular` e `salvar` funcionam igual. O painel mostra um aviso de pré-temporada em todas as telas dessa execução. No painel, o botão fica no fim da página: **Prever temporada que não começou**.

## Painel

- **Classificação:** a tabela real de hoje.
- **Previsão do modelo:** a tabela final prevista, chances de título, G4, G6 e Z4 e a chance de cada time em cada posição.
- **Jogos da temporada:** escolha o ano e veja juntos os jogos que já aconteceram (✅ Real) e as previsões para os que faltam (🤖 Previsão IA, com fundo amarelo-claro). Temporadas antigas aparecem como finalizadas, só com resultados reais.
- **Converse com a IA:** barra fixa no rodapé; a última resposta aparece logo abaixo dos destaques.
- **Fim da página:** atualizar dados históricos e gerar nova previsão, separados e com confirmação.

- Só lê o banco. Abrir o painel não roda treino nem simulação.
- Probabilidades ficam de 0 a 100. Odd justa é `1 / p`, sem margem de casa de aposta.
- As previsões dos jogos usam o estado real de hoje, sem atualizar os times entre esses jogos.
- A "projeção com posições distintas" escolhe uma posição para cada time maximizando a soma das chances. Não é a chance da tabela inteira acontecer.

## Agente de IA (Converse com a IA)

### Qual IA responde

Por padrão, um modelo que roda no seu próprio PC pelo [Ollama](https://ollama.com): grátis, sem chave e sem mandar dados para fora.

- **Modelo:** `qwen3:4b`, da Alibaba, com download de 2,5 GB. Em geral roda com 8 GB de RAM (estimativa pelo tamanho do modelo) e não precisa de placa de vídeo; com uma, fica mais rápido.
- **Por que esse:** a página do Qwen3 no Ollama marca suporte a ferramentas (tool calling), que é o que o agente usa para consultar os dados. Ele também entende português bem e é pequeno o bastante para um PC comum.
- **Mais leve:** `qwen3:1.7b` (1,4 GB), para PCs com pouca memória, mas erra mais.
- **Mais esperto:** `qwen3:8b` (5,2 GB), com 16 GB de RAM.
- Para trocar, mude `OLLAMA_MODELO` no `.env`. O modo de raciocínio longo do Qwen3 fica desligado para responder mais rápido.

Outras opções, em `BRASILEIRAO_IA_PROVEDOR` no `.env`: `claude` (API paga da Anthropic, precisa de `ANTHROPIC_API_KEY`) ou `simples` (sem IA). Se o Ollama estiver fechado ou o modelo não estiver baixado, o painel avisa e responde no modo simples.

### Instalar o Ollama no Windows

1. Baixe e rode o instalador em https://ollama.com/download (arquivo `OllamaSetup.exe`). Não precisa ser administrador.
2. No terminal (PowerShell ou o do VS Code), baixe o modelo: `ollama pull qwen3:4b`
3. Teste: `ollama run qwen3:4b "oi, tudo bem?"`. Para sair, digite `/bye`.
4. Deixe o Ollama aberto (ele fica perto do relógio do Windows) e abra o painel.

### O que o agente faz

- Usa ferramentas que leem a execução escolhida: tabela, resumo de um time, análise de um confronto, próximos jogos, ranking de chances e chance numa posição (`src/agente/`).
- Reconhece os times pelo nome, sem acento, sem o "EC"/"FC" e por apelido (Timão, Verdão, Galo, Fogão...). A lista de apelidos fica em `src/agente/dados.py`.
- A análise de confronto junta as chances do jogo, posição, pontos, Elo, forma recente (últimos 5 jogos) e o que cada time disputa, e gera insights só a partir desses números.
- Elo, médias e forma vêm de `artifacts/dados.joblib`, o arquivo que o próprio pipeline salva. Se ele não existir ou for de outra temporada, a resposta sai sem esses dados.
- Os gráficos da resposta (`src/agente/graficos.py`) são desenhados pelo painel a partir das mesmas consultas que o agente fez, então batem com o texto.
- Se você pedir para atualizar os dados ou gerar uma previsão nova, a ferramenta `pedir_atualizacao` só abre a confirmação no fim da página. O pipeline roda apenas depois do clique em **Confirmar e rodar**.
- As ações chamam as etapas do `pipeline.py` num processo separado (`src/agente/atualizacao.py`): dados históricos = `atualizar`; previsão = `treinar`, `simular` e `salvar`. A saída aparece na tela. Antes, confere se o `.env` tem `FOOTBALL_DATA_KEY` e `DATABASE_URL`.

## Limites conhecidos

- Desempate por pontos, vitórias, saldo e gols pró. Cartões e confronto direto não entram.
- G4 e G6 são posições na tabela, não garantia de vaga em torneio.
- Jogo adiado ou sem data: a simulação segue a ordem das rodadas e o painel avisa. A ordem real pode mudar as projeções.
- Jogo em andamento, suspenso ou cancelado bloqueia a publicação até ser resolvido na API.
- O CSV tem registros repetidos de 2006 com datas diferentes. Deixei como estão e eles aparecem nos avisos.

## Notebook original

`src/data/tratamento.ipynb` é o notebook onde fiz o tratamento e a modelagem. Ele usa `src/data/database.py` para falar com o banco e continua funcionando. As tabelas antigas `teams` e `matches` (`src/data/models.py`) ficaram no banco, mas o painel não usa.
