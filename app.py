import streamlit as st
import sqlite3
from datetime import datetime
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="Sistema de Triagem - Pneumonia", 
    layout="centered", 
    page_icon="🩺",
    initial_sidebar_state="expanded"
)

def inicializar_banco():
    conn = sqlite3.connect('registro_clinico.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS interacoes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            nome_arquivo TEXT,
            diagnostico TEXT,
            confianca REAL
        )
    ''')
    conn.commit()
    conn.close()

def salvar_interacao(nome_arquivo, diagnostico, confianca):
    conn = sqlite3.connect('registro_clinico.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO interacoes (timestamp, nome_arquivo, diagnostico, confianca)
        VALUES (?, ?, ?, ?)
    ''', (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), nome_arquivo, diagnostico, confianca))
    conn.commit()
    conn.close()

inicializar_banco()

@st.cache_resource
def carregar_modelo():
    model = models.efficientnet_b0()
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.55),
        nn.Linear(256, 2)
    )
    
    caminho_pesos = 'modelo_pneumonia_deep.pth'
    if os.path.exists(caminho_pesos):
        model.load_state_dict(torch.load(caminho_pesos, map_location=torch.device('cpu')))
    model.eval()
    return model

try:
    model = carregar_modelo()
    modelo_carregado = True
except Exception as e:
    modelo_carregado = False
    erro_msg = str(e)

transformacao = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

with st.sidebar:
    st.header("Painel de Controle")
    st.markdown("Status dos módulos locais:")
    
    if modelo_carregado:
        st.success("Modelo Pytorch: ATIVO")
        st.caption("Arquivo: `modelo_pneumonia_deep.pth`")
    else:
        st.error("Modelo Pytorch: FALHA")
        
    st.success("Banco de Dados: CONECTADO")
    st.caption("Engine: `SQLite3` (tabela: `interacoes`)")
    
    st.info("Dispositivo: CPU")
    
    st.markdown("---")
    st.markdown("### Parâmetros Técnicos")
    st.caption("Arquitetura base: EfficientNet-B0")
    st.caption("Camadas congeladas: Bloco 0 até 6")
    st.caption("Taxa de Dropout: 0.55")

st.title("Sistema Clínico de Triagem Digital")
st.subheader("Análise computacional de radiografias de tórax")
st.markdown("""
A ferramenta realiza o processamento de imagens de Raio-X de tórax para identificação automatizada de padrões de pneumonia, atuando como suporte na triagem médica.
""")
st.markdown("---")

if not modelo_carregado:
    st.error(f"Erro ao inicializar o sistema: {erro_msg}")

arquivo_enviado = st.file_uploader(
    "Carregar radiografia digitalizada (Formatos: PNG, JPG, JPEG):", 
    type=["png", "jpg", "jpeg"]
)

if arquivo_enviado is not None and modelo_carregado:
    col_esquerda, col_direita = st.columns([1.1, 1.0], gap="large")
    
    with col_esquerda:
        st.markdown("### Exame Digitalizado")
        st.image(arquivo_enviado, caption="Radiografia em análise.", use_column_width=True)
        
    with col_direita:
        st.markdown("### Resultado do Processamento")
        
        with st.spinner("Executando inferência na imagem..."):
            imagem_pil = Image.open(arquivo_enviado).convert('RGB')
            imagem_tensor = transformacao(imagem_pil).unsqueeze(0)
            
            with torch.no_grad():
                saidas = model(imagem_tensor)
                probabilidades = torch.softmax(saidas, dim=1)[0]
                valores, predicao = torch.max(saidas, 1)
                
            classe_id = predicao.item()
            probabilidade_final = probabilidades[classe_id].item() * 100
            
            if classe_id == 0:
                resultado_classe = "NORMAL"
            else:
                resultado_classe = "PNEUMONIA DETECTADA"
        
        with st.container(border=True):
            st.markdown("Veredito do Sistema:")
            if resultado_classe == "NORMAL":
                st.markdown(f"<h2 style='color:#2e7d32; margin-top:0px;'>{resultado_classe}</h2>", unsafe_allow_html=True)
                st.markdown("<p style='font-size:14px; color:#555;'>Transparência radiológica pulmonar dentro dos limites da normalidade. Ausência de opacidades focais ou consolidações significativas.</p>", unsafe_allow_html=True)
            else:
                st.markdown(f"<h2 style='color:#c62828; margin-top:0px;'>{resultado_classe}</h2>", unsafe_allow_html=True)
                st.markdown("<p style='font-size:14px; color:#555;'>Presença de áreas com aumento de densidade/opacidades lobares, sugerindo preenchimento alveolar de padrão inflamatório.</p>", unsafe_allow_html=True)
            
            st.markdown("---")
            st.metric(label="Grau de Confiança Estatística", value=f"{probabilidade_final:.2f}%")
            
        salvar_interacao(arquivo_enviado.name, resultado_classe, round(probabilidade_final, 2))
        st.caption("Registro salvo no banco de dados local.")

st.markdown("---")

if st.checkbox("Acessar Logs do Banco de Dados Relacional"):
    st.markdown("### Histórico de Consultas Armazenadas")
    conn = sqlite3.connect('registro_clinico.db')
    cursor = conn.cursor()
    cursor.execute("SELECT id, timestamp, nome_arquivo, diagnostico, confianca FROM interacoes ORDER BY id DESC")
    dados = cursor.fetchall()
    conn.close()
    
    if dados:
        for linha in dados:
            id_log, data, arquivo, result, conf = linha
            cor_status = "#2e7d32" if "NORMAL" in result else "#c62828"
            st.markdown(f"""
            `ID: {id_log:03d}` | **Data:** {data} | **Arquivo:** `{arquivo}` | 
            <span style='color:{cor_status}; font-weight:bold;'>{result}</span> | **Confiança:** `{conf}%`
            """, unsafe_allow_html=True)
    else:
        st.info("Nenhum registro encontrado no banco de dados.")