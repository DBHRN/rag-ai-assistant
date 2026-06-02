import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

NOMBRE_INDICE = "asistente-rag-ml"

def consultar_nube(pregunta):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Cargamos el buscador apuntando directamente al servidor externo
    vectorstore = PineconeVectorStore(index_name=NOMBRE_INDICE, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    
    system_prompt = (
        "Eres un ingeniero experto en Machine Learning. "
        "Usa únicamente el contexto recuperado para responder.\n\n"
        "Contexto:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    respuesta = rag_chain.invoke({"input": pregunta})
    
    print("\n--- RESPUESTA DESDE LA NUBE ---")
    print(respuesta["answer"])

if __name__ == "__main__":
    consultar_nube("¿Qué ventajas tiene usar Regularización L1 sobre L2?")