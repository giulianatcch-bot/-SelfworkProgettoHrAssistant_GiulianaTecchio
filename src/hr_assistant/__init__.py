import chainlit as cl
import openai
import chromadb
import os, uuid
from chromadb.utils import embedding_functions

openai_key = os.environ.get("OPENAI_API_KEY")

## FASE 1 - Lettura Files e Chunking
# Corretto il percorso: puntiamo direttamente alla cartella nella root
documents_dir = "resumes" 

documents = []
metadatas = []
ids = []

# Creiamo la cartella se non esiste, così non va in crash alla prima esecuzione
if not os.path.exists(documents_dir):
    os.makedirs(documents_dir)

for filename in os.listdir(documents_dir):
    if filename.endswith(".txt"):
        with open(os.path.join(documents_dir, filename), "r", encoding="utf-8") as file:
            # Piccola correzione: 'chunks' (con una sola c)
            chunks = file.read().replace("\n", ".").split("### ")

            for chunk in chunks:
                if not chunk.isspace() and not chunk == "":
                    documents.append(chunk)
                    metadatas.append({"source": filename})
                    guid = str(uuid.uuid4())
                    ids.append(guid)

print(f"Caricati {len(documents)} frammenti di testo nel sistema.")

## Fase 2 - Embeddings e inserimento nel DB Vettoriale
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key, model_name="text-embedding-3-small"
)

# Usiamo l'istanza Client standard (in memoria per ora)
chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="CVs", embedding_function=openai_ef
)

# Evitiamo di fare add se l'elenco è vuoto per non generare errori
if documents:
    collection.add(documents=documents, metadatas=metadatas, ids=ids)


## FASE 3 - CHAT !!!!

@cl.on_chat_start
async def on_chat_start():  # Aggiunto 'async'
    cl.user_session.set(
        "messages",
        [
            {
                "role": "system",
                "content": "Sei un assistente specializzato nel mondo HR, rispondi in modo professionale, sintetico e pragmatico. Il tuo ruolo è individuare il candidato ideale rispetto alle richieste dell'utente.",
            }
        ],
    )
    # Mandiamo un messaggio di benvenuto visibile all'utente
    await cl.Message(content="Ciao! Sono il tuo assistente HR. Chiedimi pure informazioni sui candidati.").send()


@cl.on_message
async def on_message(message: cl.Message):  # Questa è la funzione che mancava!
    # 1. Recuperiamo lo storico dei messaggi dalla sessione
    messages = cl.user_session.get("messages")
    
    # 2. Interroghiamo ChromaDB usando il testo digitato dall'utente
    results = collection.query(
        query_texts=[message.content],
        n_results=2  # Recupera i 2 frammenti di CV più pertinenti
    )
    
    # 3. Estraiamo il testo trovato dal database
    context = ""
    if results and results['documents']:
        context = "\n".join(results['documents'][0])
    
    # 4. Costruiamo il prompt per Ollama/Llama (o OpenAI a seconda di cosa usi per la chat)
    # Per ora facciamo una risposta di test simulata che mostra cosa ha trovato nel DB:
    if context:
        risposta_bot = f"Ho cercato nei CV. Ecco le informazioni più rilevanti che ho trovato:\n\n{context}"
    else:
        risposta_bot = f"Non ho trovato informazioni rilevanti nei CV per la richiesta: '{message.content}'"
    
    # 5. Salviamo il messaggio nello storico e rispondiamo all'utente
    messages.append({"role": "user", "content": message.content})
    messages.append({"role": "assistant", "content": risposta_bot})
    cl.user_session.set("messages", messages)
    
    # Invia la risposta a schermo
    await cl.Message(content=risposta_bot).send()