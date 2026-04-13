import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation


st.set_page_config(page_title="Análise de Sentimento", layout="wide")

st.title("📊 Dashboard de Análise de Sentimento")

# Upload do arquivo
df = pd.read_csv('Analise_Sentimento_Amostra.csv')

tab1, tab2, tab3 = st.tabs([
    "📊 Visão Geral",
    "⚖️ Comparações",
    "📈 Estatísticas Adicionais"
])


score_col = 'score'
app_col = 'nome_app'
text_col = df['content_en_cleaned']

df['sentimento_medio'] = (df['analise_text_blob'] + df['analise_vader']) / 2
sentiment_col = 'sentimento_medio'

df['text_length'] = df['content'].astype(str).apply(len)

with tab1:
    
    st.write("""Apps: Meu SUS Digital, MEI e Receita Federal\n Para obter os dados, foi utilizada a biblioteca " 
Google Play Scraper, onde extraí por meio de todos métodos de sort os dados, então eliminei as duplicatas e linhas com conteúdos vazios.
Após isso foi feito um método de amostragem extratificada, já que a biblioteca para traduzir demoraria dezenas de horas para" 
traduzir todos os dados. A amostra possui certa de 10 mil dados, o dataframe possui 135 mil.  """ )
    
    st.header("📊 Visão Geral")

    st.subheader("Pré-visualização dos dados")
    st.dataframe(df.head())

    apps_hist = st.multiselect(
        "Filtrar por App (apenas neste gráfico)",
        options=df['nome_app'].unique(),
        default=df['nome_app'].unique(),
        key="filtro_hist"
    )

    df_hist = df[df['nome_app'].isin(apps_hist)]

    fig_hist = px.histogram(
        df_hist,
        x=sentiment_col,
        nbins=50,
        color='nome_app'
    )

    st.plotly_chart(fig_hist, use_container_width=True)
    
with tab2:
    st.header("⚖️ Comparações")
    
    # ==============================
    # Comparação VADER vs TextBlob
    # ==============================
    st.header(" Comparação entre modelos")

    vader_col = 'analise_vader'
    blob_col = 'analise_text_blob' 
    text_col = 'content'
    df['diff'] = df[vader_col] - df[blob_col]

    fig_compare = px.scatter(df, x=vader_col, y=blob_col, opacity=0.5)
    st.plotly_chart(fig_compare, use_container_width=True)

    st.write("Correlação:", df[vader_col].corr(df[blob_col]))
    
    
    # ==============================
    # Comparação entre Apps
    # ==============================
    
    tipo_sentimento = st.selectbox(
        "Escolha a polaridade",
        ["VADER", "TextBlob", "Média"],
        key="polaridade"
    )

    mapa = {
        "VADER": vader_col,
        "TextBlob": blob_col,
        "Média": sentiment_col
    }

    col_sentimento = mapa[tipo_sentimento]

    # média por app
    app_sentiment = (
        df.groupby(app_col)[col_sentimento]
        .mean()
        .reset_index()
        .sort_values(by=col_sentimento, ascending=False)
    )

    st.subheader("📊 Polaridade Média por App")

    fig_app = px.bar(
        app_sentiment,
        x=app_col,
        y=col_sentimento,
        text=app_sentiment[col_sentimento].round(3),
        title=f"Média de Polaridade ({tipo_sentimento})"
    )

    fig_app.update_traces(textposition='outside')
    st.plotly_chart(fig_app, use_container_width=True)

    
    
    # ==============================
    # Inconsistências
    # ==============================
    st.header("6️⃣ Inconsistências")

    def classify_inconsistency(row):
        if row['score'] >= 4 and row['analise_vader'] < -0.05:
            return 'Positivo (Score) vs Negativo (Texto)'
        elif row['score'] <= 2 and row['analise_vader'] > 0.05:
            return 'Negativo (Score) vs Positivo (Texto)'
        else:
            return 'Consistente'

    df['inconsistencia'] = df.apply(classify_inconsistency, axis=1)


    counts_app = (
    df.groupby(['nome_app', 'inconsistencia'])
    .size()
    .reset_index(name='Quantidade')
    )

    fig = px.bar(
    counts_app,
    x='nome_app',
    y='Quantidade',
    color='inconsistencia',
    barmode='group',  # 👈 barras lado a lado
    text='Quantidade',
    title='Inconsistências por Aplicativo'
    )

    fig.update_traces(textposition='outside')

    st.plotly_chart(fig, use_container_width=True)
    
    
with tab3:
    st.header("📈 Estatísticas Adicionais")


    
    st.subheader("📏 Relação: Tamanho do Texto vs Polaridade")
    fig_scatter = px.scatter(
        df,
        x='text_length',
        y=sentiment_col,
        trendline="ols",
        opacity=0.5
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Correlação
    correlation = df['text_length'].corr(df[sentiment_col])

    st.subheader("📊 Correlação")
    st.metric(label="Correlação entre tamanho do texto e polaridade", value=round(correlation, 4))



    # Boxplot
    st.subheader("📦 Polaridade por Faixa de Tamanho")


    df['length_bin'] = pd.cut(df['text_length'], bins=5).astype(str)
    fig_box = px.box(df, x='length_bin', y=sentiment_col)
    st.plotly_chart(fig_box, use_container_width=True)

    
    st.subheader("Relação entre polaridade e tamanho do texto")
    with st.container(border=True):
        st.write("A correlação entre o tamanho do texto e a polaridade é de -0.2713, uma correlação negativa fraca. Juntamente aos boxplots, conseguimos ter essa noção que existe essa tendência, mesmo que fraca.")

    st.subheader("📊 Score vs Polaridade")

    fig_score = px.box(
        df,
        x='score',
        y='sentimento_medio',
        color='nome_app'
    )


    # Análise de Erro
    
    st.plotly_chart(fig_score, use_container_width=True)
    
    st.subheader("📉 Diferença entre modelos")

    df['abs_diff'] = abs(df['analise_vader'] - df['analise_text_blob'])

    fig_diff = px.histogram(df, x='abs_diff', nbins=50)

    st.plotly_chart(fig_diff, use_container_width=True)
    
    # Evolução Temporal    
    st.subheader("📅 Evolução Temporal por App")

    # ==============================
    # PREPARO
    # ==============================
    df['at'] = pd.to_datetime(df['at'], errors='coerce')
    df_time = df.dropna(subset=['at']).copy()

    # granularidade fixa (ou pode deixar seletor se quiser)
    df_time['periodo'] = df_time['at'].dt.to_period('M').astype(str)

    # ==============================
    # SELETOR DE POLARIDADE (ÚNICO)
    # ==============================
    tipo_sentimento = st.selectbox(
        "Tipo de polaridade",
        ["VADER", "TextBlob", "Média"],
        key="tempo_polaridade_unico"
    )

    mapa = {
        "VADER": "analise_vader",
        "TextBlob": "analise_text_blob",
        "Média": "sentimento_medio"
    }

    col_sentimento = mapa[tipo_sentimento]

    # ==============================
    # AGREGAÇÃO
    # ==============================
    time_sent = (
        df_time
        .groupby(['periodo', 'nome_app'])[col_sentimento]
        .mean()
        .reset_index()
    )

    # ==============================
    # PLOT — UM GRÁFICO POR APP
    # ==============================
    apps = time_sent['nome_app'].unique()

    for app in apps:
        st.markdown(f"### 📱 {app}")

        df_app = time_sent[time_sent['nome_app'] == app]

        fig = px.line(
            df_app,
            x='periodo',
            y=col_sentimento,
            markers=True,
            title=f"Evolução Temporal ({tipo_sentimento})"
        )

        st.plotly_chart(fig, use_container_width=True)
