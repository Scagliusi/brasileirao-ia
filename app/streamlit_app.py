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
from src.agente.dados import DadosBrasileirao, carregar_extras, carregar_jogos_reais, pct
from src.agente.graficos import graficos_para
from src.config import ARTEFATOS
from src.simulation.pre_temporada import ALPHA_ELO
REDUCAO_ELO=round((1-ALPHA_ELO)*100)
from src.agente.agente import responder, descricao_provedor, AJUDA
from src.agente.atualizacao import (NOMES, explicar_falha, ler_times, rodar_pipeline, salvar_times,
                                    verificar_requisitos)

st.set_page_config(page_title='Brasileirão IA', page_icon=str(Path(__file__).with_name('bola.png')), layout='wide')

from src.agente.graficos import AZUL, AZUL_CLARO, AZUL_ESCURO, CINZA, VERMELHO, AMBAR

BOLA = Path(__file__).with_name('bola.svg').read_text(encoding='utf-8')
st.markdown(f'''<style>
.block-container {{padding-top: 1.6rem;}}
.hero {{background: linear-gradient(120deg, {AZUL_ESCURO} 0%, {AZUL} 100%); color: #fff;
        padding: 1.3rem 1.6rem; border-radius: 16px; margin-bottom: 1.2rem;
        display: flex; align-items: center; gap: 1rem; box-shadow: 0 6px 20px rgba(30,58,138,.18);}}
.hero h1 {{color: #fff; margin: 0; font-size: 2rem; padding: 0;}}
.hero p {{margin: .2rem 0 0; opacity: .88;}}
.hero svg {{flex: none; filter: drop-shadow(0 2px 4px rgba(0,0,0,.25));}}
div[data-testid="stMetric"] {{background: #fff; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: .8rem 1rem; box-shadow: 0 1px 3px rgba(15,23,42,.06);}}
div[data-testid="stMetricValue"] {{color: {AZUL_ESCURO}; font-weight: 700;}}
.destaque {{background: #fff; border-radius: 14px; padding: .9rem 1.1rem; border: 1px solid #E2E8F0;
        height: 100%; box-shadow: 0 1px 3px rgba(15,23,42,.06);}}
.destaque small {{text-transform: uppercase; letter-spacing: .05em; color: #64748B;}}
.destaque b {{display: block; font-size: 1.35rem; margin-top: .15rem; color: #0F172A;}}
</style>
<div class="hero">{BOLA.replace('width="40" height="40"', 'width="52" height="52"')}<div><h1>Brasileirão IA</h1>
<p>Classificação real e projeções com base nos resultados disponíveis.</p></div></div>''', unsafe_allow_html=True)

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
    cor = {'G4': 'rgba(29,78,216,.16)', 'G6': 'rgba(96,165,250,.16)', 'Z4': 'rgba(220,38,38,.12)'}.get(linha['Zona'], '')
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
    st.caption('Para atualizar os dados ou gerar uma previsão nova, vá ao fim da página.')

def resultado_atualizacao(onde='topo'):
    """Resultado da última execução do pipeline feita pelo painel, no topo e de novo no fim da página."""
    resultado=st.session_state.get('ultima_atualizacao')
    if not resultado:
        return
    ok,saida,nome=resultado
    if ok:
        st.success(f'{nome}: concluído.')
    else:
        st.error(f'{nome}: parou no meio. Nada novo foi publicado, por isso o painel continua mostrando a execução anterior.')
        st.warning('**Motivo:** '+explicar_falha(saida))
    if onde=='fim':
        with st.expander('Saída do pipeline'):
            st.code(saida)
        st.session_state.pop('ultima_atualizacao',None)

def times_que_ficaram(temporada_anterior):
    """Times da temporada anterior sem os 4 últimos (rebaixados), como ponto de partida da lista nova."""
    try:
        candidatos=execucoes()
        candidatos=candidatos.loc[candidatos['temporada'].eq(temporada_anterior)]
        if candidatos.empty:
            return []
        _,tabelas=consultar(int(candidatos['id'].max()))
        tabela=tabelas['classificacao_atual'].sort_values('posicao')
        times=tabela['time'].tolist()
        return times[:-4] if len(times)>4 else times
    except Exception:
        return []

def secao_atualizar(ultima_temporada=None,nova_sugerida=None):
    """Fim da página: dados históricos, previsão e pré-temporada separados, sempre com confirmação."""
    st.divider()
    pedido=st.session_state.get('pedido_atualizacao')
    falhou=bool(st.session_state.get('ultima_atualizacao')) and not st.session_state['ultima_atualizacao'][0]
    with st.expander('Atualizar dados e previsão',expanded=bool(pedido) or falhou):
        resultado_atualizacao('fim')
        temporada=st.number_input('Temporada em andamento (ou que acabou de terminar)',min_value=2024,max_value=2100,
                                  value=int(ultima_temporada or 2026),step=1)
        historico_col,previsao_col=st.columns(2)
        with historico_col:
            st.markdown('**Dados históricos**')
            st.caption('Busca na API os jogos já realizados, trata e recalcula features, Elo e médias. '
                       'Não muda o painel até você gerar a previsão.')
            if st.button(NOMES['historico'],width='stretch'):
                st.session_state['pedido_atualizacao']=pedido={'temporada':int(temporada),'acao':'historico'}
        with previsao_col:
            st.markdown('**Previsão da temporada**')
            st.caption('Treina o modelo com os dados históricos processados, simula 1.000 temporadas e publica no banco.')
            if st.button(NOMES['previsao'],width='stretch'):
                st.session_state['pedido_atualizacao']=pedido={'temporada':int(temporada),'acao':'previsao'}
        st.markdown('**Temporada que ainda não começou (pré-temporada)**')
        st.caption('Parte da tabela zerada, com médias e Elo do fim da temporada anterior '
                   f'(Elo puxado {REDUCAO_ELO}% de volta para a média).')
        nova=int(st.number_input('Temporada nova',min_value=2024,max_value=2100,
                                 value=int(nova_sugerida or (ultima_temporada or 2026)+1),step=1))
        lista=ler_times(nova)
        if lista:
            st.caption(f'Lista de times de {nova}: {len(lista)} times em src/data/times_{nova}.txt. '
                       'Ela só é usada se a API ainda não tiver o calendário.')
        else:
            st.info(f'Se a API ainda não tiver o calendário de {nova} (o normal antes do campeonato), a previsão precisa '
                    f'da lista dos 20 times de {nova}. Preencha abaixo e salve.')
        if st.toggle(f'Editar a lista de times de {nova}',value=not lista):
            sugestao=lista or times_que_ficaram(nova-1)
            texto='\n'.join(sugestao)
            if not lista and sugestao:
                texto+='\n# Acima: os times de '+str(nova-1)+' sem os 4 rebaixados. Adicione os 4 promovidos da Série B.'
            digitado=st.text_area('Um time por linha. Linhas com # são ignoradas.',texto,height=260,key=f'lista_{nova}')
            if st.button(f'Salvar lista de {nova}'):
                try:
                    salvos=salvar_times(nova,digitado)
                    st.success(f'Lista salva em src/data/times_{nova}.txt com {len(salvos)} times.')
                    if len(salvos)!=20:
                        st.warning(f'O Brasileirão tem 20 times e a lista tem {len(salvos)}.')
                except ValueError as erro:
                    st.error(str(erro))
        if st.button(NOMES['pre_temporada'],width='stretch'):
            st.session_state['pedido_atualizacao']=pedido={'temporada':nova,'acao':'pre_temporada'}
        if pedido:
            confirmar_pedido(pedido)

def confirmar_pedido(pedido):
    acao,temporada=pedido['acao'],pedido['temporada']
    with st.container(border=True):
        st.markdown(f"**{NOMES[acao]} · temporada {temporada}?**")
        st.caption('Leva alguns minutos; deixe esta página aberta.')
        faltando=verificar_requisitos(acao)
        for item in faltando:
            st.error(item)
        confirmar,cancelar=st.columns(2)
        if cancelar.button('Cancelar',width='stretch'):
            st.session_state.pop('pedido_atualizacao',None)
            st.rerun()
        if confirmar.button('Confirmar e rodar',type='primary',width='stretch',disabled=bool(faltando)):
            with st.status('Rodando o pipeline...',expanded=True) as status:
                saida=st.empty()
                ok,texto=rodar_pipeline(temporada,lambda parcial: saida.code(parcial),acao)
                status.update(label='Concluído' if ok else 'Parou no meio',state='complete' if ok else 'error')
            st.session_state.pop('pedido_atualizacao',None)
            st.session_state['ultima_atualizacao']=(ok,texto[-6000:],NOMES[acao])
            st.cache_data.clear()
            st.rerun()

resultado_atualizacao()
try:
    historico=execucoes()
except Exception:
    st.error('Não foi possível consultar o PostgreSQL. Confira se o serviço está ligado e a configuração DATABASE_URL no .env.')
    st.info('Na primeira utilização, execute atualizar_resultados.cmd na pasta do projeto.')
    secao_atualizar()
    st.stop()
if historico.empty:
    st.info('Ainda não há uma execução completa publicada. Execute atualizar_resultados.cmd.')
    st.caption('Execuções antigas incompletas permanecem no banco, mas não aparecem como uma projeção completa.')
    secao_atualizar()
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
pre_temporada=any('pré-temporada' in str(a) for a in meta.get('avisos') or [])
if pre_temporada:
    st.info(f"**Previsão de pré-temporada {int(registro['temporada'])}.** A temporada ainda não começou: "
            'tudo aqui é previsão da IA, feita a partir do fim da temporada anterior, com o Elo puxado '
            f'{REDUCAO_ELO}% de volta para a média. A tabela atual está zerada.')
elif jogos.empty:
    st.info(f"**A temporada {int(registro['temporada'])} já terminou.** Não sobrou jogo para simular, então as chances "
            'são só 100% ou 0%: é a tabela final. Para prever a próxima temporada, use "Prever temporada que não começou" '
            'no fim da página.')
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
destaque(e,'Líder hoje',lider['time'],f"{int(lider['pontos'])} pontos em {int(lider['jogos'])} jogos",AZUL)
destaque(f,'Favorito ao título',favorito['time'],f"{pct(favorito['prob_titulo'])} de chance",AMBAR)
destaque(g,'Maior risco de Z4',risco['time'],f"{pct(risco['prob_z4'])} de chance",VERMELHO)
st.write('')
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


# ---------- conversa com o agente: barra fixa no rodapé, respostas logo abaixo dos destaques ----------
st.subheader('Converse com a IA')
dados=DadosBrasileirao(real,resumo,posicoes,jogos,
                       {**meta,'temporada':int(registro['temporada']),'num_simulacoes':int(registro['num_simulacoes'])},
                       extras=extras_pipeline(int(registro['temporada'])))
chave=chave_api()
conversa=st.session_state.setdefault('conversa',{}).setdefault(execucao_id,[])
pergunta=st.chat_input('Pergunte sobre um time ou jogo. Ex.: quais as chances do Timão empatar contra o Verdão?')
st.caption('Digite na barra lá embaixo. '+descricao_provedor(chave))
if pergunta:
    conversa.append({'role':'user','content':pergunta})
    with st.spinner('Consultando os resultados...'):
        anteriores=[{'role':m['role'],'content':m['content']} for m in conversa[:-1]][-10:]
        resposta=responder(pergunta,dados,anteriores,chave=chave)
    conversa.append({'role':'assistant','content':resposta.texto,
                     'passos':[(p.ferramenta,p.argumentos,p.ok) for p in resposta.passos],'via_ia':resposta.via_ia})
    if resposta.pede_atualizacao:
        st.session_state['pedido_atualizacao']={'temporada':resposta.pede_atualizacao,'acao':resposta.acao}
        st.rerun()
if not conversa:
    with st.expander('Exemplos de perguntas'):
        st.markdown(AJUDA)
else:
    def mostrar(m):
        with st.chat_message(m['role']):
            st.markdown(m['content'])
            if m['role']=='assistant' and m.get('passos'):
                for grafico in graficos_para(m['passos'],dados):
                    st.altair_chart(grafico,width='stretch')
            if m.get('passos'):
                with st.expander(('O que o agente consultou' if m.get('via_ia') else 'O que o modo simples consultou')):
                    for nome,args,ok in m['passos']:
                        st.markdown(f"- `{nome}({', '.join(f'{k}={v!r}' for k,v in args.items())})`" + ('' if ok else ' (não encontrou)'))
    inicio=max(0,len(conversa)-2)  # a última pergunta e resposta ficam à vista
    if inicio:
        with st.expander(f'Conversa anterior ({inicio//2} perguntas)'):
            for m in conversa[:inicio]:
                mostrar(m)
    for m in conversa[inicio:]:
        mostrar(m)
    if st.button('Limpar conversa'):
        conversa.clear()
        st.rerun()
st.write('')

tabela_tab,previsao,clubes,confrontos,metodo=st.tabs(['Classificação','Previsão do modelo','Meu time','Jogos da temporada','Como foi calculado'])
with tabela_tab:
    st.subheader('Classificação atual')
    tabela=real.assign(Zona=real['posicao'].map(zona))
    st.dataframe(tabela.style.apply(pintar_zona,axis=1),hide_index=True,width='stretch',height=740,
        column_config={'posicao':st.column_config.NumberColumn('#',width='small'),'time':'Time','jogos':'J',
                       'pontos':'Pts','vitorias':'V','gols_pro':'GP','gols_contra':'GC','saldo_gols':'SG'})
    st.caption('Azul forte: G4 · azul claro: G6 · vermelho: Z4.')
    baixar(real,'classificacao_'+str(execucao_id))
with previsao:
    st.subheader(f"Como o modelo vê o fim da temporada {int(registro['temporada'])}")
    if pre_temporada:
        st.caption('🔮 Pré-temporada: nenhum jogo foi disputado ainda. Ponto de partida: médias e Elo do fim da '
                   f'temporada anterior, com o Elo puxado {REDUCAO_ELO}% de volta para a média.')
    st.caption(f"{int(registro['num_simulacoes'])} temporadas simuladas a partir da tabela real, jogo a jogo, "
               'com a regressão logística e o Monte Carlo do projeto. Percentuais de 0 a 100.')
    matriz=posicoes.pivot(index='time',columns='posicao',values='probabilidade').sort_index(axis=1)
    linhas,colunas=linear_sum_assignment(-matriz.to_numpy(dtype=float))
    proj=pd.DataFrame({'Posição':matriz.columns[colunas],'time':matriz.index[linhas],
                      'Chance nessa posição':matriz.to_numpy()[linhas,colunas]}).sort_values('Posição')
    proj=proj.merge(resumo,on='time',how='left').merge(real[['time','pontos']],on='time',how='left')
    proj=proj.assign(Zona=proj['Posição'].map(zona))
    st.markdown('**Tabela final prevista**')
    st.dataframe(proj.style.apply(pintar_zona,axis=1),hide_index=True,width='stretch',height=740,
        column_order=['Posição','time','pontos','Chance nessa posição','prob_titulo','prob_g4','prob_g6','prob_z4','posicao_media'],
        column_config={'Posição':st.column_config.NumberColumn('#',width='small'),'time':'Time','pontos':'Pts hoje',
                       'Chance nessa posição':st.column_config.NumberColumn('Chance na posição',format='%.1f%%'),
                       'posicao_media':st.column_config.NumberColumn('Posição média',format='%.1f'),**PROB})
    st.caption('Cada time recebe uma posição diferente, escolhida para maximizar a soma das chances individuais. '
               'Não é a chance da tabela inteira acontecer. G4 e G6 são posições, não garantia de vaga.')
    baixar(resumo,'times_'+str(execucao_id))
    left,right=st.columns(2)
    with left:
        st.markdown('**Chance de título**')
        top=resumo.sort_values('prob_titulo',ascending=False).head(10)
        base=alt.Chart(top).encode(y=alt.Y('time:N',sort='-x',title=None),
            x=alt.X('prob_titulo:Q',title='Probabilidade (%)',scale=alt.Scale(domain=[0,100])),
            tooltip=['time',alt.Tooltip('prob_titulo:Q',format='.1f')])
        st.altair_chart((base.mark_bar(color=AZUL,cornerRadiusEnd=4)+
                         base.mark_text(align='left',dx=4).encode(text=alt.Text('prob_titulo:Q',format='.1f')))
                        .properties(height=330),width='stretch')
    with right:
        st.markdown('**Risco de Z4**')
        z4=resumo.sort_values('prob_z4',ascending=False).head(10)
        base=alt.Chart(z4).encode(y=alt.Y('time:N',sort='-x',title=None),
            x=alt.X('prob_z4:Q',title='Probabilidade (%)',scale=alt.Scale(domain=[0,100])),
            tooltip=['time',alt.Tooltip('prob_z4:Q',format='.1f')])
        st.altair_chart((base.mark_bar(color=VERMELHO,cornerRadiusEnd=4)+
                         base.mark_text(align='left',dx=4).encode(text=alt.Text('prob_z4:Q',format='.1f')))
                        .properties(height=330),width='stretch')
    st.markdown('**Chance de cada time em cada posição**')
    st.altair_chart(alt.Chart(posicoes).mark_rect().encode(
        x=alt.X('posicao:O',title='Posição'),y=alt.Y('time:N',title=None,sort=proj['time'].tolist()),
        color=alt.Color('probabilidade:Q',scale=alt.Scale(scheme='blues',domain=[0,100]),title='%'),
        tooltip=['time','posicao',alt.Tooltip('probabilidade:Q',format='.1f')]).properties(height=520),width='stretch')
    with st.expander('Ver a matriz em números'):
        st.dataframe(matriz.round(1),width='stretch')
    baixar(posicoes,'posicoes_'+str(execucao_id))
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
        color=alt.Color('Zona:N',scale=alt.Scale(domain=['G4','G6','Meio','Z4'],range=[AZUL,AZUL_CLARO,CINZA,VERMELHO]),
                        legend=alt.Legend(orient='top',title=None)),
        tooltip=['posicao',alt.Tooltip('probabilidade:Q',format='.1f')]),width='stretch')
    st.subheader('Partidas restantes do time')
    st.dataframe(jogos.loc[jogos['mandante'].eq(time)|jogos['visitante'].eq(time)].sort_values(['rodada','data_jogo']),hide_index=True,width='stretch')
@st.cache_resource(ttl=300)
def jogos_reais():
    try:
        return carregar_jogos_reais(ARTEFATOS)
    except Exception:
        return None

REAL,IA='✅ Real','🤖 Previsão IA'

def pintar_tipo(linha):
    return ['background-color: rgba(245,158,11,.13)' if linha['Tipo']==IA else '' for _ in linha]

with confrontos:
    st.subheader('Jogos da temporada')
    todos_reais=jogos_reais()
    temporadas=set(historico['temporada'].astype(int))
    if todos_reais is not None:
        temporadas|=set(todos_reais['ano_campeonato'].dropna().astype(int))
    temporadas=sorted(temporadas,reverse=True)
    ano=st.selectbox('Temporada',temporadas,index=temporadas.index(int(registro['temporada'])))
    reais=(todos_reais.loc[todos_reais['ano_campeonato'].eq(ano)] if todos_reais is not None else pd.DataFrame())
    if ano==int(registro['temporada']):
        previstos,origem=jogos,execucao_id
    else:
        ids=historico.loc[historico['temporada'].astype(int).eq(ano),'id']
        previstos,origem=pd.DataFrame(),None
        if len(ids):
            origem=int(ids.max())
            previstos=consultar(origem)[1]['probabilidades_jogos'].drop(columns=['id','execucao_id'])
    if reais.empty and previstos.empty:
        situacao='Sem dados'
    elif reais.empty:
        situacao='Não começou'
    elif previstos.empty:
        situacao='Finalizada'
    else:
        situacao='Em andamento'
    c1,c2,c3=st.columns(3)
    c1.metric('Situação',situacao)
    c2.metric('Jogos reais',len(reais))
    c3.metric('Previsões da IA',len(previstos))
    st.caption(f'{REAL}: resultado que aconteceu, vindo do CSV histórico ou da API.  \n'
               f'{IA}: chances calculadas pelo modelo do projeto (regressão logística + Monte Carlo)'
               + (f', execução {origem}' if origem else '') + '. Não é resultado, é estimativa.')
    if todos_reais is None:
        st.caption('Os resultados reais aparecem aqui depois de atualizar os dados históricos no fim da página.')
    linhas_reais=pd.DataFrame({'Tipo':REAL,'rodada':reais.get('rodada'),'data_jogo':reais.get('data'),
        'mandante':reais.get('time_mandante'),'visitante':reais.get('time_visitante'),
        'Placar':[f'{int(m)} x {int(v)}' for m,v in zip(reais.get('gols_mandante',[]),reais.get('gols_visitante',[]))]})
    linhas_ia=(previstos.assign(Tipo=IA,Placar='—') if not previstos.empty else pd.DataFrame())
    vista=pd.concat([linhas_reais,linhas_ia],ignore_index=True)
    if not vista.empty:
        vista['data_jogo']=pd.to_datetime(vista['data_jogo'],errors='coerce')
    if vista.empty:
        st.info('Ainda não há jogos nem previsões para esta temporada.')
    else:
        times=sorted(set(vista['mandante'].dropna())|set(vista['visitante'].dropna()))
        filtros=st.columns(3)
        clube=filtros[0].selectbox('Filtrar time',['Todos']+times)
        rodada=filtros[1].selectbox('Filtrar rodada',['Todas']+sorted(vista['rodada'].dropna().astype(int).unique().tolist()))
        tipo=filtros[2].selectbox('Mostrar',['Tudo','Só reais','Só previsões da IA'])
        if clube!='Todos':vista=vista.loc[vista['mandante'].eq(clube)|vista['visitante'].eq(clube)]
        if rodada!='Todas':vista=vista.loc[vista['rodada'].eq(rodada)]
        if tipo=='Só reais':vista=vista.loc[vista['Tipo'].eq(REAL)]
        if tipo=='Só previsões da IA':vista=vista.loc[vista['Tipo'].eq(IA)]
        vista=vista.sort_values(['rodada','data_jogo'],na_position='last')
        previsao_vista=vista.loc[vista['Tipo'].eq(IA)]
        if not previsao_vista.empty:
            st.markdown(f'**{IA}: chances de cada jogo restante**')
            grafico=previsao_vista.head(20).assign(Jogo=lambda d: d['mandante']+' x '+d['visitante'])
            grafico=grafico.melt(id_vars=['Jogo'],value_vars=['prob_h','prob_d','prob_a'],var_name='Resultado',value_name='Chance')
            grafico['Resultado']=grafico['Resultado'].map({'prob_h':'Mandante','prob_d':'Empate','prob_a':'Visitante'})
            st.altair_chart(alt.Chart(grafico).mark_bar().encode(
                y=alt.Y('Jogo:N',sort=None,title=None),x=alt.X('Chance:Q',stack='normalize',title=None,axis=alt.Axis(format='%')),
                color=alt.Color('Resultado:N',scale=alt.Scale(domain=['Mandante','Empate','Visitante'],range=[AZUL,CINZA,AMBAR]),
                                legend=alt.Legend(orient='top',title=None)),
                order=alt.Order('Resultado:N',sort='descending'),
                tooltip=['Jogo','Resultado',alt.Tooltip('Chance:Q',format='.1f')]).properties(height=28*grafico['Jogo'].nunique()+40),width='stretch')
            if len(previsao_vista)>20: st.caption('O gráfico mostra as 20 primeiras previsões; a tabela mostra todas.')
        colunas=[c for c in ['Tipo','rodada','data_jogo','mandante','Placar','visitante','prob_h','prob_d','prob_a',
                             'odd_justa_h','odd_justa_d','odd_justa_a'] if c in vista]
        st.dataframe(vista[colunas].style.apply(pintar_tipo,axis=1),hide_index=True,width='stretch',column_config={
            'rodada':'Rodada','data_jogo':st.column_config.DatetimeColumn('Data',format='DD/MM/YYYY'),
            'mandante':'Mandante','visitante':'Visitante',
            'prob_h':st.column_config.ProgressColumn('IA: mandante (%)',format='%.1f',min_value=0,max_value=100),
            'prob_d':st.column_config.ProgressColumn('IA: empate (%)',format='%.1f',min_value=0,max_value=100),
            'prob_a':st.column_config.ProgressColumn('IA: visitante (%)',format='%.1f',min_value=0,max_value=100),
            'odd_justa_h':st.column_config.NumberColumn('Odd justa M',format='%.2f'),
            'odd_justa_d':st.column_config.NumberColumn('Odd justa E',format='%.2f'),
            'odd_justa_a':st.column_config.NumberColumn('Odd justa V',format='%.2f')})
        baixar(vista[colunas],'jogos_'+str(ano))
with metodo:
    st.markdown('''**Modelo:** regressão logística B, 27 features; EWM com span=5; Elo com K=18 e regressão sazonal de 0,75.

**Simulação:** cada temporada começa no estado real. Após cada placar, pontos, médias e Elo são atualizados. Desempates usam pontos, vitórias, saldo e gols pró. Critérios disciplinares e outros desempates oficiais não são modelados.

**Publicação:** os resultados são gravados juntos. Repetir a mesma publicação reutiliza seu ID, sem duplicação.

**Atualização:** no fim da página, **Atualizar dados históricos** busca os jogos já realizados e recalcula features; **Gerar nova previsão** treina, simula e publica. O `atualizar_resultados.cmd` faz as duas coisas. Abrir o painel não executa o Monte Carlo.

**Odds justas:** 1 dividido pela probabilidade, sem margem.

**Converse com a IA:** a barra no rodapé da página fala com um agente (por padrão um modelo local e gratuito, pelo Ollama) que entende a pergunta, acha os times (inclusive por apelido) e consulta só os resultados publicados e o último estado do pipeline (Elo, médias e jogos da temporada). Os gráficos da resposta usam esses mesmos números. Ele não altera o modelo, o treino nem os dados.''')
    st.write('Seed:',meta.get('seed'))
    st.write('Calculado em (UTC):',meta.get('gerado_em'))
    st.caption('A métrica de validação não foi recalculada nesta publicação. Fica vazia em vez de reutilizar um resultado antigo.')

def sugestoes_temporada():
    ultima=int(historico['temporada'].max())
    try:
        mais_recente=json.loads(historico.iloc[0]['metadados'] or '{}')
    except (TypeError,ValueError):
        mais_recente={}
    ja_pre=any('pré-temporada' in str(a) for a in mais_recente.get('avisos') or [])
    return ultima,(ultima if ja_pre else ultima+1)

secao_atualizar(*sugestoes_temporada())
