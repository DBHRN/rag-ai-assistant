import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Cargar tu API Key de forma segura
load_dotenv()

# Rutas estrictas de tu arquitectura local
RUTA_PDF = "./documentos_fuente/dive_into_deep_learning.pdf" # <-- CAMBIA ESTO AL NOMBRE REAL DE TU PDF
RUTA_DB = "./base_vectorial"

def procesar_libro():
    print(f"📄 Paso 1: Leyendo el documento gigante desde {RUTA_PDF}...")
    try:
        loader = PyPDFLoader(RUTA_PDF)
        documentos = loader.load()
        print(f"✅ Lectura completada. Total de páginas detectadas: {len(documentos)}")
    except Exception as e:
        print(f"❌ Error al leer el PDF. Verifica que el nombre sea correcto. Detalle: {e}")
        return

    # 2. Dividir en Chunks (Fragmentos)
    # Explicación: Cortamos bloques de 1000 caracteres. El "overlap" de 200 asegura 
    # que no cortemos una idea por la mitad entre un bloque y el siguiente.
    print("✂️ Paso 2: Dividiendo el texto en fragmentos lógicos (Chunks)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documentos)
    print(f"✅ Texto dividido en {len(chunks)} fragmentos.")

    # 3. Convertir a Vectores y guardar en ChromaDB
    print("🧠 Paso 3: Convirtiendo texto a vectores y guardando en ChromaDB...")
    print("⏳ Esto tomará unos minutos dependiendo de tu internet. No cierres la terminal...")
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Esto crea la base de datos y la guarda físicamente en la carpeta RUTA_DB
    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=RUTA_DB
    )
    
    print(f"🎉 ¡Éxito absoluto! Tu base de datos vectorial está lista en la carpeta: {RUTA_DB}")

if __name__ == "__main__":
    procesar_libro()