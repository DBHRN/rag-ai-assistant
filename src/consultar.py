import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Cargar credenciales
load_dotenv()

RUTA_DB = "./base_vectorial"

def hacer_pregunta(pregunta_usuario):
    print("🧠 Conectando a la memoria vectorial local...")
    
    # 2. Cargar la base de datos existente (No procesa el PDF, solo lee la base ya creada)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory=RUTA_DB, embedding_function=embeddings)
    
    # 3. Configurar el "Retriever" (El buscador)
    # Le decimos que extraiga solo los 4 fragmentos matemáticamente más relevantes
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    # 4. Configurar el LLM
    # Usamos temperatura 0.0 para que sea un asistente estricto, frío y calculador, cero alucinaciones.
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    
    # 5. La Plantilla de Control (Prompt Engineering)
    # Aquí es donde encadenamos al modelo para que no invente cosas.
    system_prompt = (
        "Eres un ingeniero experto en Machine Learning. "
        "Usa ÚNICAMENTE los siguientes fragmentos de contexto recuperados para responder a la pregunta. "
        "Si la respuesta no se encuentra en el contexto, di explícitamente 'No tengo información sobre esto en el documento base'. "
        "No uses tu conocimiento previo. Responde de forma técnica, clara y estructurada.\n\n"
        "Contexto:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 6. Unir todo en el pipeline RAG
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    print(f"\n🔎 Analizando los 2742 fragmentos para resolver: '{pregunta_usuario}'")
    
    # 7. Ejecutar la búsqueda y la generación
    respuesta = rag_chain.invoke({"input": pregunta_usuario})
    
    # 8. Mostrar Resultados y Trazabilidad
    print("\n✅ --- RESPUESTA DEL ASISTENTE ---")
    print(respuesta["answer"])
    
    print("\n📚 --- TRAZABILIDAD DE DATOS (Fuentes) ---")
    for i, doc in enumerate(respuesta["context"]):
        # Extrae el número de página de los metadatos que LangChain guardó en el Paso 1
        pagina = doc.metadata.get('page', 'Desconocida')
        print(f"Fuente {i+1}: Página {pagina}")

if __name__ == "__main__":
    # Haz una pregunta técnica que sepas que el libro debe contener
    pregunta_prueba = "¿Qué es exactamente el 'Overfitting' (sobreajuste) y cómo se puede prevenir?"
    hacer_pregunta(pregunta_prueba)