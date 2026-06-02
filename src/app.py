import json
import os
from openai import OpenAI
from pinecone import Pinecone

# Nombre del índice que ya vive en tu nube de Pinecone
NOMBRE_INDICE = "asistente-rag-ml"

def lambda_handler(event, context):
    try:
        # 1. Extraer la pregunta de la petición web
        body = json.loads(event.get("body", "{}"))
        pregunta = body.get("pregunta", "¿Qué es el overfitting?")

        # 2. Inicializar los clientes oficiales y nativos
        openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
        index = pc.Index(NOMBRE_INDICE)

        # 3. Generar el vector de la pregunta (Embedding) de forma nativa
        response_embedding = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=[pregunta]
        )
        vector_pregunta = response_embedding.data[0].embedding

        # 4. Consultar directamente a Pinecone por los 4 fragmentos más cercanos
        resultado_busqueda = index.query(
            vector=vector_pregunta,
            top_k=4,
            include_metadata=True
        )

        # 5. Extraer el texto de los fragmentos recuperados
        # LangChain guarda el texto automáticamente bajo la clave "text" en los metadatos
        contexto_fragmentos = []
        for match in resultado_busqueda.get("matches", []):
            metadata = match.get("metadata", {})
            if "text" in metadata:
                contexto_fragmentos.append(metadata["text"])
        
        contexto_total = "\n\n".join(contexto_fragmentos)

        # 6. Crear el prompt de control estricto para el LLM
        system_prompt = (
            "Eres un experto en Machine Learning.\n"
            "Usa únicamente el contexto recuperado para responder a la pregunta. "
            "Si la respuesta no está ahí, di que no tienes información en el documento base.\n\n"
            f"Contexto:\n{contexto_total}"
        )

        # 7. Generar la respuesta con el modelo de chat
        response_chat = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": pregunta}
            ]
        )

        respuesta_final = response_chat.choices[0].message.content

        # 8. Respuesta estructurada para la web (CORS incluido)
        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({"resultado": respuesta_final})
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({"error": str(e)})
        }