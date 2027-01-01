"""Painel de consulta; nunca executa treinamento ou simulação ao abrir."""
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import altair as alt
import streamlit as st
from scipy.optimize import linear_sum_assignment
from src.data.persistencia import listar_execucoes, ler_resultados
from src.agente.dados import DadosBrasileirao, carregar_extras, pct
from src.agente.graficos import graficos_para
from src.config import ARTEFATOS
from src.agente.agente import responder, tem_chave, AJUDA
from src.agente.atualizacao import rodar_pipeline, verificar_requisitos

st.set_page_config(page_title='Brasileirão IA', page_icon='⚽', layout='wide')

VERDE, VERMELHO, AZUL = '#168567', '#C0392B', '#2E6FBA'
st.markdown(f'''<style>
.block-container {{padding-top: 1.6rem;}}
.hero {{background: linear-gradient(120deg, {VERDE} 0%, #0E5C47 100%); color: #fff;
        padding: 1.2rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;}}
.hero h1 {{color: #fff; margin: 0; font-size: 2rem;}}
.hero p {{margin: .2rem 0 0; opacity: .9;}}
div[data-testid="stMetric"] {{background: #F1F7F4; border: 1px solid #D5E8DF;
        border-radius: 12px; padding: .7rem 1rem;}}
.destaque {{border-radius: 12px; padding: .8rem 1rem; border: 1px solid #E3E8E6; height: 100%;}}
.destaque small {{text-transform: uppercase; letter-spacing: .04em; opacity: .7;}}
.destaque b {{display: block; font-size: 1.25rem; margin-top: .15rem;}}
</style>
<div class="hero"><h1>⚽ Brasileirão IA</h1>
<p>Classificação real e projeções com base nos resultados disponíveis.</p></div>''', unsafe_allow_html=True)

@st.cache_data(ttl=60)
def execucoes():
    return listar_execucoes()

@st.cache_data(ttl=60)
def consultar(identificador):
    return ler_resultados(identificador)

PROB = {c: st.column_config.ProgressColumn(t, format='%.1f%%', min_value=0, max_value=100)
        for c, t in [('prob_titulo','Título'),('prob_g4','G4'),('prob_g6','G6'),('prob_z4','Z4')]}

def zona(posicao):
    if posicao <= 4: return 'G4'
    if posicao <= 6: return 'G6'
    if posicao >= 17: return 'Z4'
    return ''

def pintar_zona(linha):
    cor = {'G4': 'rgba(22,133,103,.16)', 'G6': 'rgba(46,111,186,.13)', 'Z4': 'rgba(192,57,43,.14)'}.get(linha['Zona'], '')
    return [f'background-color: {cor}' if cor else '' for _ in linha]

def destaque(col, titulo, valor, detalhe, cor):
    col.markdown(f'<div class="destaque" style="border-left: 5px solid {cor}"><small>{titulo}</small>'
                 f'<b>{valor}</b>{detalhe}</div>', unsafe_allow_html=True)

def baixar(df, nome):
    st.download_button('Baixar tabela (CSV)', df.to_csv(index=False).encode('utf-8-sig'),
                       nome+'.csv', 'text/csv', key=nome)

with st.sidebar:
    st.header('Consulta')
    if st.button('Recarregar resultados', width='stretch'):
        st.cache_data.clear()
    st.caption('Consulta com cache de até 60 segundos. O botão força uma nova leitura.')
    st.header('Atualizar dados')
    temporada_nova=st.number_input('Temporada',min_value=2024,max_value=2100,value=2026,step=1)
    if st.button('Atualizar dados',width='stretch'):
        st.session_state['pedido_atualizacao']=int(temporada_nova)
    st.caption('Busca jogos novos na API, treina, simula e publica. Pede confirmação antes.')

def painel_atualizacao():
    """Confirmação e execução do pipeline completo, pedido pela barra lateral ou pelo agente."""
    resultado=st.session_state.pop('ultima_atualizacao',None)
    if resultado:
        ok,saida=resultado
        (st.success if ok else st.error)('Dados atualizados e publicados.' if ok else
                                         'A atualização parou. Os resultados anteriores continuam no banco.')
        with st.expander('Saída do pipeline'):
            st.code(saida)
    temporada=st.session_state.get('pedido_atualizacao')
    if not temporada:
        return
    with st.container(border=True):
        st.markdown(f'**Atualizar os dados da temporada {temporada}?**')
        st.caption('Busca os jogos na API, trata, treina, simula 1.000 temporadas e grava no PostgreSQL. '
                   'Leva alguns minutos; deixe esta página aberta.')
        faltando=verificar_requisitos()
        for item in faltando:
            st.error(item)
        confirmar,cancelar=st.columns(2)
        if cancelar.button('Cancelar',width='stretch'):
            st.session_state.pop('pedido_atualizacao',None)
            st.rerun()
        if confirmar.button('Atualizar agora',type='primary',width='stretch',disabled=bool(faltando)):
            with st.status('Rodando o pipeline...',expanded=True) as status:
                saida=st.empty()
                ok,texto=rodar_pipeline(temporada,lambda parcial: saida.code(parcial))
                status.update(label='Concluído' if ok else 'A atualização parou',state='complete' if ok else 'error')
            st.session_state.pop('pedido_atualizacao',None)
            st.session_state['ultima_atualizacao']=(ok,texto[-6000:])
            st.cache_data.clear()
            st.rerun()

painel_atualizacao()
try:
    historico=execucoes()
except Exception:
    st.error('Não foi possível consultar o PostgreSQL. Confira se o serviço está ligado e a configuração DATABASE_URL no .env.')
    st.info('Na primeira utilização, execute atualizar_resultados.cmd na pasta do projeto.')
    st.stop()
if historico.empty:
    st.info('Ainda não há uma execução completa publicada. Execute atualizar_resultados.cmd.')
    st.caption('Execuções antigas incompletas permanecem no banco, mas não aparecem como uma projeção completa.')
    st.stop()

def rotulo(identificador):
    r=historico.loc[historico['id'].eq(identificador)].iloc[0]
    return f"Execução {int(identificador)} · {int(r['temporada'])} · {int(r['num_simulacoes'])} simulações"

with st.sidebar:
    escolhido=st.selectbox('Execução publicada',historico['id'].astype(int).tolist(),format_func=rotulo)
try:
    execucao_id,tabelas=consultar(escolhido)
except Exception:
    st.error('Falha ao ler as tabelas desta execução. Recarregue ou verifique a conexão.')
    st.stop()
if execucao_id is None:
    st.warning('Execução indisponível. Recarregue a consulta.')
    st.stop()
registro=historico.loc[historico['id'].eq(escolhido)].iloc[0]
try:
    meta=json.loads(registro['metadados'] or '{}')
except (TypeError,ValueError):
    meta={}
real=tabelas['classificacao_atual'].sort_values('posicao').drop(columns=['id','execucao_id'])
resumo=tabelas['probabilidades_times'].drop(columns=['id','execucao_id'])
posicoes=tabelas['probabilidades_posicao'].drop(columns=['id','execucao_id'])
jogos=tabelas['probabilidades_jogos'].drop(columns=['id','execucao_id'])
if real.empty or resumo.empty or posicoes.empty:
    st.error('Execução incompleta. Publique novamente pelo pipeline.')
    st.stop()
st.caption(f"Temporada {int(registro['temporada'])} · execução {execucao_id} · última partida na base: {meta.get('ultima_partida') or 'não informada'}")
for aviso in meta.get('avisos') or []:
    st.warning(aviso)
a,b,c,d=st.columns(4)
a.metric('Times',len(real))
b.metric('Jogos realizados',meta.get('jogos_realizados') or int(real['jogos'].sum()/2))
c.metric('Jogos restantes',len(jogos))
d.metric('Temporadas simuladas',str(int(registro['num_simulacoes'])))
lider=real.iloc[0]
favorito=resumo.sort_values('prob_titulo',ascending=False).iloc[0]
risco=resumo.sort_values('prob_z4',ascending=False).iloc[0]
e,f,g=st.columns(3)
destaque(e,'Líder hoje',lider['time'],f"{int(lider['pontos'])} pontos em {int(lider['jogos'])} jogos",VERDE)
destaque(f,'Favorito ao título',favorito['time'],f"{pct(favorito['prob_titulo'])} de chance",AZUL)
destaque(g,'Maior risco de Z4',risco['time'],f"{pct(risco['prob_z4'])} de chance",VERMELHO)
st.write('')
visao,clubes,distribuicao,confrontos,pergunte,metodo=st.tabs(['Campeonato','Meu time','Posições','Próximos jogos','Pergunte à IA','Como foi calculado'])
with visao:
    left,right=st.columns(2)
    with left:
        st.subheader('Classificação atual')
        tabela=real.assign(Zona=real['posicao'].map(zona))
        st.dataframe(tabela.style.apply(pintar_zona,axis=1),hide_index=True,width='stretch',height=740,
            column_config={'posicao':st.column_config.NumberColumn('#',width='small'),'time':'Time','jogos':'J',
                           'pontos':'Pts','vitorias':'V','gols_pro':'GP','gols_contra':'GC','saldo_gols':'SG'})
        st.caption('Verde: G4 · azul: G6 · vermelho: Z4.')
        baixar(real,'classificacao_'+str(execucao_id))
    with right:
        st.subheader('Chance de título')
        top=resumo.sort_values('prob_titulo',ascending=False).head(10)
        base=alt.Chart(top).encode(y=alt.Y('time:N',sort='-x',title=None),
            x=alt.X('prob_titulo:Q',title='Probabilidade (%)',scale=alt.Scale(domain=[0,100])),
            tooltip=['time',alt.Tooltip('prob_titulo:Q',format='.1f')])
        st.altair_chart((base.mark_bar(color=VERDE,cornerRadiusEnd=4)+
                         base.mark_text(align='left',dx=4).encode(text=alt.Text('prob_titulo:Q',format='.1f')))
                        .properties(height=330),width='stretch')
        st.subheader('Risco de Z4')
        z4=resumo.sort_values('prob_z4',ascending=False).head(6)
        base=alt.Chart(z4).encode(y=alt.Y('time:N',sort='-x',title=None),
            x=alt.X('prob_z4:Q',title='Probabilidade (%)',scale=alt.Scale(domain=[0,100])),
            tooltip=['time',alt.Tooltip('prob_z4:Q',format='.1f')])
        st.altair_chart((base.mark_bar(color=VERMELHO,cornerRadiusEnd=4)+
                         base.mark_text(align='left',dx=4).encode(text=alt.Text('prob_z4:Q',format='.1f')))
                        .properties(height=220),width='stretch')
    st.subheader('Probabilidades por time')
    st.caption('Percentuais de 0 a 100. G4 e G6 são posições na tabela, não garantias de vagas em competições continentais.')
    st.dataframe(resumo.sort_values('prob_titulo',ascending=False),hide_index=True,width='stretch',
        column_config={'time':'Time','posicao_media':st.column_config.NumberColumn('Posição média',format='%.1f'),**PROB})
    baixar(resumo,'times_'+str(execucao_id))
with clubes:
    time=st.selectbox('Escolha seu time',sorted(real['time'].tolist()))
    r=resumo.loc[resumo['time'].eq(time)].iloc[0]
    atual=real.loc[real['time'].eq(time)].iloc[0]
    st.markdown(f"### {time}  \n{int(atual['posicao'])}º lugar · {int(atual['pontos'])} pontos · "
                f"{int(atual['vitorias'])} vitórias · saldo {int(atual['saldo_gols']):+d}")
    cols=st.columns(4)
    for col,k,t in zip(cols,['prob_titulo','prob_g4','prob_g6','prob_z4'],['Título','G4','G6','Z4']):
        col.metric(t,pct(r[k]))
    st.caption(f"Posição média simulada: {float(r['posicao_media']):.1f}. É uma média, não uma posição garantida.")
    dist=posicoes.loc[posicoes['time'].eq(time)].sort_values('posicao')
    st.altair_chart(alt.Chart(dist.assign(Zona=dist['posicao'].map(lambda p: zona(p) or 'Meio'))).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('posicao:O',title='Posição final'),y=alt.Y('probabilidade:Q',title='Probabilidade (%)'),
        color=alt.Color('Zona:N',scale=alt.Scale(domain=['G4','G6','Meio','Z4'],range=[VERDE,AZUL,'#9AA7A1',VERMELHO]),
                        legend=alt.Legend(orient='top',title=None)),
        tooltip=['posicao',alt.Tooltip('probabilidade:Q',format='.1f')]),width='stretch')
    st.subheader('Partidas restantes do time')
    st.dataframe(jogos.loc[jogos['mandante'].eq(time)|jogos['visitante'].eq(time)].sort_values(['rodada','data_jogo']),hide_index=True,width='stretch')
with distribuicao:
    st.subheader('Chance em cada posição')
    matriz=posicoes.pivot(index='time',columns='posicao',values='probabilidade').sort_index(axis=1)
    st.altair_chart(alt.Chart(posicoes).mark_rect().encode(
        x=alt.X('posicao:O',title='Posição'),y=alt.Y('time:N',title=None),
        color=alt.Color('probabilidade:Q',scale=alt.Scale(scheme='greens',domain=[0,100]),title='%'),
        tooltip=['time','posicao',alt.Tooltip('probabilidade:Q',format='.1f')]).properties(height=520),width='stretch')
    st.dataframe(matriz.round(1),width='stretch')
    baixar(posicoes,'posicoes_'+str(execucao_id))
    st.subheader('Projeção com posições distintas')
    st.caption('Maximiza a soma das probabilidades individuais ao atribuir uma posição a cada time. Não é uma probabilidade conjunta da tabela inteira.')
    linhas,colunas=linear_sum_assignment(-matriz.to_numpy(dtype=float))
    proj=pd.DataFrame({'Posição':matriz.columns[colunas],'Time':matriz.index[linhas],
                      'Chance nessa posição (%)':matriz.to_numpy()[linhas,colunas]}).sort_values('Posição')
    st.dataframe(proj,hide_index=True,width='stretch')
with confrontos:
    st.subheader('Previsões dos jogos restantes')
    st.caption('Usam o estado real atual, sem atualizar times entre estes confrontos. Datas da API podem mudar, especialmente em partidas adiadas.')
    if jogos.empty:
        st.info('Não há jogos restantes nesta execução.')
    else:
        filtros=st.columns(2)
        clube=filtros[0].selectbox('Filtrar time',['Todos']+sorted(real['time'].tolist()))
        rodada=filtros[1].selectbox('Filtrar rodada',['Todas']+sorted(jogos['rodada'].dropna().astype(int).unique().tolist()))
        vista=jogos.copy()
        if clube!='Todos':vista=vista.loc[vista['mandante'].eq(clube)|vista['visitante'].eq(clube)]
        if rodada!='Todas':vista=vista.loc[vista['rodada'].eq(rodada)]
        vista=vista.sort_values(['rodada','data_jogo'])
        if vista.empty:
            st.info('Nenhum jogo com esses filtros.')
        else:
            grafico=vista.head(20).assign(Jogo=lambda d: d['mandante']+' x '+d['visitante'])
            grafico=grafico.melt(id_vars=['Jogo'],value_vars=['prob_h','prob_d','prob_a'],var_name='Resultado',value_name='Chance')
            grafico['Resultado']=grafico['Resultado'].map({'prob_h':'Mandante','prob_d':'Empate','prob_a':'Visitante'})
            st.altair_chart(alt.Chart(grafico).mark_bar().encode(
                y=alt.Y('Jogo:N',sort=None,title=None),x=alt.X('Chance:Q',stack='normalize',title=None,axis=alt.Axis(format='%')),
                color=alt.Color('Resultado:N',scale=alt.Scale(domain=['Mandante','Empate','Visitante'],range=[VERDE,'#B8C4BF',AZUL]),
                                legend=alt.Legend(orient='top',title=None)),
                order=alt.Order('Resultado:N',sort='descending'),
                tooltip=['Jogo','Resultado',alt.Tooltip('Chance:Q',format='.1f')]).properties(height=28*grafico['Jogo'].nunique()+40),width='stretch')
            if len(vista)>20: st.caption('O gráfico mostra os 20 primeiros jogos; a tabela mostra todos.')
        st.dataframe(vista,hide_index=True,width='stretch',column_config={
            'id_api':None,'rodada':'Rodada','data_jogo':st.column_config.DatetimeColumn('Data',format='DD/MM/YYYY'),
            'mandante':'Mandante','visitante':'Visitante',
            'prob_h':st.column_config.ProgressColumn('Mandante (%)',format='%.1f',min_value=0,max_value=100),
            'prob_d':st.column_config.ProgressColumn('Empate (%)',format='%.1f',min_value=0,max_value=100),
            'prob_a':st.column_config.ProgressColumn('Visitante (%)',format='%.1f',min_value=0,max_value=100),
            'odd_justa_h':st.column_config.NumberColumn('Odd justa M',format='%.2f'),
            'odd_justa_d':st.column_config.NumberColumn('Odd justa E',format='%.2f'),
            'odd_justa_a':st.column_config.NumberColumn('Odd justa V',format='%.2f')})
        baixar(vista,'jogos_'+str(execucao_id))
@st.cache_resource(ttl=300)
def extras_pipeline(temporada):
    """Elo, médias e jogos do último pipeline (artifacts/dados.joblib), se existir e for da mesma temporada."""
    try:
        return carregar_extras(ARTEFATOS,temporada)
    except Exception:
        return None

def chave_api():
    try:
        return st.secrets.get('ANTHROPIC_API_KEY')
    except Exception:  # sem arquivo secrets.toml
        return None

with pergunte:
    st.subheader('Pergunte à IA')
    dados=DadosBrasileirao(real,resumo,posicoes,jogos,
                           {**meta,'temporada':int(registro['temporada']),'num_simulacoes':int(registro['num_simulacoes'])},
                           extras=extras_pipeline(int(registro['temporada'])))
    chave=chave_api()
    if tem_chave(chave):
        st.caption('O agente usa o Claude e só consulta os resultados desta execução. Ele não treina nem simula nada.')
    else:
        st.info('Modo simples: sem ANTHROPIC_API_KEY no .env, respondo só perguntas comuns, sem IA. Veja o .env.example.')
    with st.expander('Exemplos de perguntas'):
        st.markdown(AJUDA)
    conversa=st.session_state.setdefault('conversa',{}).setdefault(execucao_id,[])
    if conversa and st.button('Limpar conversa'):
        conversa.clear()
    caixa=st.container()
    pergunta=st.chat_input('Ex.: quem ganha Flamengo x Palmeiras?')
    if pergunta:
        conversa.append({'role':'user','content':pergunta})
        with caixa, st.spinner('Consultando os resultados...'):
            anteriores=[{'role':m['role'],'content':m['content']} for m in conversa[:-1]][-10:]
            resposta=responder(pergunta,dados,anteriores,chave=chave)
        conversa.append({'role':'assistant','content':resposta.texto,
                         'passos':[(p.ferramenta,p.argumentos,p.ok) for p in resposta.passos],'via_ia':resposta.via_ia})
        if resposta.pede_atualizacao:
            st.session_state['pedido_atualizacao']=resposta.pede_atualizacao
            st.rerun()
    with caixa:
        for m in conversa:
            with st.chat_message(m['role']):
                st.markdown(m['content'])
                if m['role']=='assistant' and m.get('passos'):
                    for grafico in graficos_para(m['passos'],dados):
                        st.altair_chart(grafico,width='stretch')
                if m.get('passos'):
                    with st.expander(('O que o agente consultou' if m.get('via_ia') else 'O que o modo simples consultou')):
                        for nome,args,ok in m['passos']:
                            st.markdown(f"- `{nome}({', '.join(f'{k}={v!r}' for k,v in args.items())})`" + ('' if ok else ' (não encontrou)'))

with metodo:
    st.markdown('''**Modelo:** regressão logística B, 27 features; EWM com span=5; Elo com K=18 e regressão sazonal de 0,75.

**Simulação:** cada temporada começa no estado real. Após cada placar, pontos, médias e Elo são atualizados. Desempates usam pontos, vitórias, saldo e gols pró. Critérios disciplinares e outros desempates oficiais não são modelados.

**Publicação:** os resultados são gravados juntos. Repetir a mesma publicação reutiliza seu ID, sem duplicação.

**Atualização:** execute `atualizar_resultados.cmd` na pasta do projeto. Depois clique em **Recarregar resultados**. Abrir o painel não executa o Monte Carlo.

**Odds justas:** 1 dividido pela probabilidade, sem margem.

**Pergunte à IA:** o agente entende a pergunta, acha os times (inclusive por apelido) e consulta só os resultados publicados e o último estado do pipeline (Elo, médias e jogos da temporada). Os gráficos da resposta usam esses mesmos números. Ele não altera o modelo, o treino nem os dados.''')
    st.write('Seed:',meta.get('seed'))
    st.write('Calculado em (UTC):',meta.get('gerado_em'))
    st.caption('A métrica de validação não foi recalculada nesta publicação. Fica vazia em vez de reutilizar um resultado antigo.')

