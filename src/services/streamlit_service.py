import os

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config.logger import logger
from src.services.openai_service import get_response
from src.utils.prompt import generate_prompt


# Carregar dados
@st.cache_data(ttl=3600, show_spinner=False)
def load_data():
    """
    Loads the ENEM 2023 data from a Parquet file, optimizes data types by converting
    object columns to category, and caches the result for 3600 seconds.

    Returns:
        pd.DataFrame: The loaded and optimized data.
    """

    df = pd.read_parquet("./data/output/enem_2023_tratado.parquet")

    # Otimização de tipos de dados
    for col in df.select_dtypes(include=["object"]):
        df[col] = df[col].astype("category")

    return df


# Funções de visualização
@st.cache_data(ttl=600)
def generate_comparison_chart(_df, area_col, chart_type, selected_area):
    """
    Gera um gráfico comparativo para uma coluna específica do ENEM.

    Parameters
    ----------
    _df : pd.DataFrame
        DataFrame com os dados do ENEM.
    area_col : str
        Nome da coluna a ser analisada.
    chart_type : str
        Tipo de gráfico a ser gerado.
    selected_area : str
        Nome da área do conhecimento analisada.

    Returns
    -------
    fig : plotly.graph_objs.Figure
        Gráfico comparativo gerado.
    """
    if chart_type == "Boxplot Simplificado":
        # Amostra para melhor performance
        sample_df = _df.sample(min(5000, len(_df)), random_state=42)
        fig = px.box(
            sample_df,
            x="INTERNET",
            y=area_col,
            color="INTERNET",
            points=None,  # Remove pontos individuais para performance
            title=f"Distribuição de {selected_area}",
        )
        fig.update_layout(showlegend=False)

    elif chart_type == "Histograma Agregado":
        fig = px.histogram(
            _df,
            x=area_col,
            color="INTERNET",
            barmode="overlay",
            opacity=0.7,
            nbins=30,  # Menos bins para performance
            histnorm="percent",  # Normalizado para melhor comparação
            title=f"Distribuição Percentual de {selected_area}",
        )

    else:  # Médias Comparadas
        agg_df = (
            _df.groupby(["RENDA_SIMPLIFICADA", "INTERNET"], observed=True)[area_col]
            .mean()
            .reset_index()
        )
        fig = px.bar(
            agg_df,
            x="RENDA_SIMPLIFICADA",
            y=area_col,
            color="INTERNET",
            barmode="group",
            title=f"Médias de {selected_area} por Renda e Internet",
        )

    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig


@st.cache_data(ttl=600)
def generate_area_comparison(_df, area_options):
    """
    Gera um gráfico comparativo entre as diferentes áreas do conhecimento, mostrando
    a média e o percentil 50% das notas em cada área para os alunos com e sem acesso
    à internet em casa.

    Parameters
    ----------
    _df : pd.DataFrame
        DataFrame com os dados do ENEM.
    area_options : dict
        Dicionário com as áreas do conhecimento como chaves e os respectivos nomes
        das colunas como valores.

    Returns
    -------
    fig : plotly.graph_objs.Figure
        Gráfico comparativo gerado.
    """

    # Pré-agregação para performance
    area_stats = []
    for area_name, area_col in area_options.items():
        if area_name == "Média Geral":
            continue
        stats = _df.groupby("INTERNET", observed=True)[area_col].describe()[
            ["mean", "50%"]
        ]
        stats["Área"] = area_name
        area_stats.append(stats.reset_index())

    stats_df = pd.concat(area_stats)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Ciências da Natureza",
            "Ciências Humanas",
            "Linguagens e Códigos",
            "Matemática",
        ],
    )

    # Adicionar apenas os gráficos principais
    for i, area in enumerate(
        ["Ciências da Natureza", "Ciências Humanas", "Linguagens", "Matemática"]
    ):
        row = (i // 2) + 1
        col = (i % 2) + 1

        area_df = stats_df[stats_df["Área"] == area]

        fig.add_trace(
            go.Bar(
                x=area_df["INTERNET"], y=area_df["mean"], name=area, showlegend=False
            ),
            row=row,
            col=col,
        )

    fig.update_layout(height=600, title_text="Comparação entre Áreas (Médias)")
    return fig


# Função para gerar sumário com IA
@st.cache_data(ttl=3600)
def generate_ai_summary(data_summary, selected_area, chart_type):
    """
    Gera um sumário automático baseado em uma análise de dados do ENEM.

    Parameters
    ----------
    data_summary : pandas.DataFrame
        Resumo estatístico dos dados em forma de DataFrame.
    selected_area : str
        Nome da área do conhecimento analisada.
    chart_type : str
        Tipo de visualização utilizada.

    Returns
    -------
    str
        Sumário gerado pela IA.
    """
    try:
        prompt = generate_prompt(data_summary, selected_area, chart_type)
        logger.info("Prompt gerado com sucesso.")
        logger.debug(f"Prompt gerado: {prompt}")

        response = get_response(prompt)
        logger.info("Sumário gerado com sucesso.")
        logger.debug(f"Sumário gerado: {response}")

        return response
    except Exception as e:
        logger.error(f"Erro ao gerar sumário: {e}")
        st.error(f"Erro ao gerar sumário: {e}")
        return "Não foi possível gerar o sumário automático."


def user_input_features(features):
    # Dicionário para armazenar as respostas (inicializa com zeros)
    data = {col: 0 for col in features}  # features é a lista de colunas do modelo
    
    # Seção 1: Dados Pessoais e Escolares
    st.header("📌 Dados Pessoais e Escolares")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Sexo (já one-hot encoded)
        sexo = st.radio("Sexo", ["Masculino", "Feminino"])
        data['TP_SEXO_M'] = 1 if sexo == "Masculino" else 0
        data['TP_SEXO_F'] = 1 if sexo == "Feminino" else 0
        
    with col2:
        # Cor/Raça (one-hot encoded)
        cor_raca = st.selectbox("Cor/Raça", [
            "Não declarado", "Branca", "Preta", "Parda", "Amarela", "Indígena"
        ])
        data['TP_COR_RACA_0'] = 1 if cor_raca == "Não declarado" else 0
        data['TP_COR_RACA_1'] = 1 if cor_raca == "Branca" else 0
        data['TP_COR_RACA_2'] = 1 if cor_raca == "Preta" else 0
        data['TP_COR_RACA_3'] = 1 if cor_raca == "Parda" else 0
        data['TP_COR_RACA_4'] = 1 if cor_raca == "Amarela" else 0
        data['TP_COR_RACA_5'] = 1 if cor_raca == "Indígena" else 0
    
    with col3:
        # Situação de Conclusão do EM
        data['TP_ST_CONCLUSAO'] = st.selectbox("Situação escolar", [
            "Já concluí o Ensino Médio",
            "Estou cursando e concluirei o Ensino Médio em 2023",
            "Não concluí e não estou cursando o Ensino Médio"
        ], index=0)
        
        # Convertendo para numérico
        data['TP_ST_CONCLUSAO'] = {
            "Já concluí o Ensino Médio": 1,
            "Estou cursando e concluirei o Ensino Médio em 2023": 2,
            "Não concluí e não estou cursando o Ensino Médio": 4
        }[data['TP_ST_CONCLUSAO']]

    # Seção 2: Dados da Escola
    st.header("🏫 Dados da Escola")
    col1, col2 = st.columns(2)
    
    with col1:
        # Tipo de Escola (one-hot encoded)
        tipo_escola = st.radio("Tipo de escola", [
            "Não respondeu", "Pública", "Privada"
        ])
        data['TP_ESCOLA_1'] = 1 if tipo_escola == "Não respondeu" else 0
        data['TP_ESCOLA_2'] = 1 if tipo_escola == "Pública" else 0
        data['TP_ESCOLA_3'] = 1 if tipo_escola == "Privada" else 0

    with col2:
        # Ano de Conclusão do EM
        data['TP_ANO_CONCLUIU'] = st.selectbox("Ano de conclusão do Ensino Médio", [
            "Não informado",
            "2022",
            "2021",
            "2020",
            "2019",
            "2018",
            "2017",
            "2016",
            "2015",
            "2014",
            "2013",
            "2012",
            "2011",
            "2010",
            "2009",
            "2008",
            "2007",
            "Antes de 2007"
        ], index=0)  # Default: "Não informado"
        
        # Convertendo para numérico (como no treino)
        ano_mapping = {
            "Não informado": 0,
            "2022": 1,
            "2021": 2,
            "2020": 3,
            "2019": 4,
            "2018": 5,
            "2017": 6,
            "2016": 7,
            "2015": 8,
            "2014": 9,
            "2013": 10,
            "2012": 11,
            "2011": 12,
            "2010": 13,
            "2009": 14,
            "2008": 15,
            "2007": 16,
            "Antes de 2007": 17
        }
        data['TP_ANO_CONCLUIU'] = ano_mapping[data['TP_ANO_CONCLUIU']]

    # Seção 3: Questionário Socioeconômico
    st.header("🏠 Questionário Socioeconômico")
    
    st.subheader("Família")
    col1, col2 = st.columns(2)
    
    with col1:
        # Q001: Escolaridade do pai
        data['Q001'] = st.selectbox("Escolaridade do pai", [
            "Nunca estudou", "Fundamental incompleto", "Fundamental completo",
            "Médio incompleto", "Médio completo", "Superior incompleto", "Superior completo"
        ], index=2)
        data['Q001'] = {
            "Nunca estudou": 0,
            "Fundamental incompleto": 1,
            "Fundamental completo": 2,
            "Médio incompleto": 3,
            "Médio completo": 4,
            "Superior incompleto": 5,
            "Superior completo": 6
        }[data['Q001']]
    
    with col2:
        # Q002: Escolaridade da mãe
        data['Q002'] = st.selectbox("Escolaridade da mãe", [
            "Nunca estudou", "Fundamental incompleto", "Fundamental completo",
            "Médio incompleto", "Médio completo", "Superior incompleto", "Superior completo"
        ], index=2)
        data['Q002'] = {
            "Nunca estudou": 0,
            "Fundamental incompleto": 1,
            "Fundamental completo": 2,
            "Médio incompleto": 3,
            "Médio completo": 4,
            "Superior incompleto": 5,
            "Superior completo": 6
        }[data['Q002']]
    
    st.subheader("Ocupação dos Pais")
    col1, col2 = st.columns(2)
    
    with col1:
        # Q003: Ocupação do pai (agora retornando números)
        data['Q003'] = st.selectbox("Ocupação do pai", [
            "Lavrador, agricultor sem empregados, bóia fria, criador de animais (gado, porcos, galinhas, etc.)",
            "Diarista, empregado doméstico, cuidador de idosos, babá, motorista particular",
            "Padeiro, cozinheiro industrial, sapateiro, costureiro, torneiro mecânico, operário de fábrica",
            "Professor (ensino básico), técnico, policial, militar baixa patente, corretor, gerente",
            "Médico, engenheiro, dentista, advogado, juiz, professor universitário, empresário",
            "Não sei"
        ], index=5)
        # Convertendo para valores numéricos (A=0, B=1, ..., F=5)
        data['Q003'] = ord({
            "Lavrador, agricultor sem empregados, bóia fria, criador de animais (gado, porcos, galinhas, etc.)": 'A',
            "Diarista, empregado doméstico, cuidador de idosos, babá, motorista particular": 'B',
            "Padeiro, cozinheiro industrial, sapateiro, costureiro, torneiro mecânico, operário de fábrica": 'C',
            "Professor (ensino básico), técnico, policial, militar baixa patente, corretor, gerente": 'D',
            "Médico, engenheiro, dentista, advogado, juiz, professor universitário, empresário": 'E',
            "Não sei": 'F'
        }[data['Q003']]) - ord('A')

    with col2:
        # Q004: Ocupação da mãe (agora retornando números)
        data['Q004'] = st.selectbox("Ocupação da mãe", [
            "Lavradora, agricultora sem empregados, bóia fria, criadora de animais (gado, porcos, galinhas, etc.)",
            "Diarista, empregada doméstica, cuidadora de idosos, babá, motorista particular",
            "Padeira, cozinheira industrial, sapateira, costureira, torneira mecânica, operária de fábrica",
            "Professora (ensino básico), técnica, policial, militar baixa patente, corretora, gerente",
            "Médica, engenheira, dentista, advogada, juíza, professora universitária, empresária",
            "Não sei"
        ], index=5)
        # Convertendo para valores numéricos (A=0, B=1, ..., F=5)
        data['Q004'] = ord({
            "Lavradora, agricultora sem empregados, bóia fria, criadora de animais (gado, porcos, galinhas, etc.)": 'A',
            "Diarista, empregada doméstica, cuidadora de idosos, babá, motorista particular": 'B',
            "Padeira, cozinheira industrial, sapateira, costureira, torneira mecânica, operária de fábrica": 'C',
            "Professora (ensino básico), técnica, policial, militar baixa patente, corretora, gerente": 'D',
            "Médica, engenheira, dentista, advogada, juíza, professora universitária, empresária": 'E',
            "Não sei": 'F'
        }[data['Q004']]) - ord('A')
    
    st.subheader("Recursos Educacionais")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Q006: Renda familiar
        data['Q006'] = st.selectbox("Renda familiar mensal", [
            "A - Nenhuma Renda",
            "B - Até R$ 1.320,00",
            "C - De R$ 1.320,01 até R$ 1.980,00",
            "D - De R$ 1.980,01 até R$ 2.640,00",
            "E - De R$ 2.640,01 até R$ 3.300,00",
            "F - De R$ 3.300,01 até R$ 3.960,00",
            "G - De R$ 3.960,01 até R$ 5.280,00",
            "H - De R$ 5.280,01 até R$ 6.600,00",
            "I - De R$ 6.600,01 até R$ 7.920,00",
            "J - De R$ 7.920,01 até R$ 9.240,00",
            "K - De R$ 9.240,01 até R$ 10.560,00",
            "L - De R$ 10.560,01 até R$ 11.880,00",
            "M - De R$ 11.880,01 até R$ 13.200,00",
            "N - De R$ 13.200,01 até R$ 15.840,00",
            "O - De R$ 15.840,01 até R$ 19.800,00",
            "P - De R$ 19.800,01 até R$ 26.400,00",
            "Q - Acima de R$ 26.400,00"
        ], index=1)  # Default: "Até R$ 1.320,00"
        
        # Mapeamento para valores numéricos (A=0, B=1, ..., Q=16)
        data['Q006'] = ord(data['Q006'][0]) - ord('A')
    
    with col2:
        # Q024: Computador em casa
        data['Q024'] = st.selectbox("Quantos computadores tem em casa?", [
            "A - Não",
            "B - Sim, um",
            "C - Sim, dois",
            "D - Sim, três",
            "E - Sim, quatro ou mais"
        ], index=0)
        data['Q024'] = ord(data['Q024'][0]) - ord('A')

    with col3:
        # Q025: Internet em casa
        data['Q025'] = 1 if st.radio("Tem internet em casa?", ["Sim", "Não"]) == "Sim" else 0
    
    # Cria DataFrame com todas as colunas (preenchendo as não respondidas com 0)
    input_df = pd.DataFrame([data])
    
    # Garante a ordem correta das colunas
    input_df = input_df[features]
    
    return input_df


@st.cache_data(ttl=3600, show_spinner=False)
def load_models_columns():
    # Carrega o modelo e as colunas salvas
    model = joblib.load('data/output/modelo_xgb_enem.pkl')
    features = joblib.load('data/output/colunas_modelo.pkl')
    return model, features
