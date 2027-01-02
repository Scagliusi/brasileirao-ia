# Brasileirão IA

Projeto pessoal para prever o Campeonato Brasileiro. Comecei num notebook, tratando os dados e treinando o modelo, e depois organizei o código em módulos com um painel em Streamlit.

## Como funciona

1. **Dados:** junto o histórico de jogos (CSV, desde 2003) com os jogos de 2024 em diante da API [football-data.org](https://www.football-data.org/).
2. **Features:** para cada jogo calculo Elo e médias recentes (EWM) de pontos, gols e vitórias, gerais e por mando de campo.
3. **Modelo:** regressão logística que dá a chance de vitória do mandante, empate ou vitória do visitante.
4. **Monte Carlo:** simulo o resto da temporada 1.000 vezes, jogo a jogo, atualizando tabela, médias e Elo depois de cada placar.
5. **Painel:** os resultados vão para o PostgreSQL e o Streamlit mostra a tabela, as chances de título, G4, G6 e Z4 e as previsões de cada jogo.
6. **Converse com a IA:** uma barra fixa no rodapé do painel onde dá para perguntar em português, do jeito que se fala ("quais as chances do Timão empatar contra o Verdão?"). Um agente acha os times, busca os números no banco e responde com insights e gráficos. Por padrão ele usa o `qwen3:4b`, um modelo grátis que roda no seu PC pelo Ollama.

## Como rodar (Windows)

Você precisa do Python 3.11 ou mais novo e de um PostgreSQL rodando.

1. Copie `.env.example` para `.env` e preencha `DATABASE_URL` e `FOOTBALL_DATA_KEY`. Para a conversa com IA, instale o Ollama e rode `ollama pull qwen3:4b` (veja [docs/COMO_FUNCIONA.md](docs/COMO_FUNCIONA.md)).
2. Dê dois cliques em `atualizar_resultados.cmd` para buscar os jogos, treinar, simular e salvar no banco.
3. Dê dois cliques em `abrir_app.cmd` para abrir o painel no navegador.

Também dá para atualizar pelo painel, no fim da página, em **Atualizar dados e previsão**. São duas ações separadas: **Atualizar dados históricos** (busca os jogos já realizados e recalcula as features) e **Gerar nova previsão** (treina, simula e publica). As duas pedem confirmação antes de rodar.

Os arquivos `.cmd` são atalhos do Windows: cada um roda os comandos de terminal por você. Na primeira vez eles criam o ambiente virtual (`.venv`) e instalam o `requirements.txt`.

Pelo terminal, sempre na pasta do projeto (a que tem o `pipeline.py`), com o `.venv` ativado:

```powershell
python pipeline.py completo --temporada 2026 --simulacoes 1000 --seed 42
python -m streamlit run app/streamlit_app.py
python -m unittest discover -s tests -v
```

## Estrutura

```
app/streamlit_app.py        painel
pipeline.py                 etapas: atualizar, treinar, simular, salvar
src/data/                   leitura do CSV e da API, banco de dados e o notebook original
src/features/               Elo e médias recentes
src/models/                 treino da regressão logística
src/simulation/             estado atual dos times e Monte Carlo
src/agente/                 agente de IA da conversa no painel
tests/                      testes com dados de exemplo
```

Detalhes do método, das hipóteses e de cada comando estão em [docs/COMO_FUNCIONA.md](docs/COMO_FUNCIONA.md).
