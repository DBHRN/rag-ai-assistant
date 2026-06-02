import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

RUTA_PDF = "./documentos_fuente/dive_into_deep_learning.pdf" # <-- Verifica el nombre de tu PDF
NOMBRE_INDICE = "asistente-rag-ml"

def subir_a_la_nube():
    print("📄 Leyendo el PDF...")
    loader = PyPDFLoader(RUTA_PDF)
    documentos = loader.load()

    print("✂️ Fragmentando el documento...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documentos)

    print(f"🧠 Conectando con Pinecone y subiendo {len(chunks)} vectores a la nube...")
    print("⏳ Esto enviará los datos a internet. Puede tomar un par de minutos...")
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Este comando toma los fragmentos, calcula sus vectores y los aloja en Pinecone
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=NOMBRE_INDICE
    )
    
    print("🎉 ¡Éxito! Tus datos ahora viven permanentemente en la nube de Pinecone.")

if __name__ == "__main__":
    subir_a_la_nube()