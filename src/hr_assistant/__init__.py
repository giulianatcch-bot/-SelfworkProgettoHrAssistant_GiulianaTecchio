import chainlit as cl
import openai
import chromadb
import os, uuid, sys, traceback
from chromadb.utils import embedding_functions
from dotenv import load_dotenv


src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if src_path not in sys.path:
    sys.path.insert(0, src_path)


from hr_assistant.config import Config



load_dotenv()
# Recupero la chiave API di OpenAI dal file .env
openai_key = os.environ.get("OPENAI_API_KEY")

# Inizializzo il client ufficiale di OpenAI per la chat
client_openai = openai.OpenAI(api_key=openai_key)

## =========================================================================
## FASE 2 - Inizializzazione DB Vettoriale
## =========================================================================
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key, model_name=Config.MODEL_NAME
)

# Inizializzo il client persistente di ChromaDB
chroma_client = chromadb.PersistentClient(path=Config.PERSISTENT_DIR)

collection = chroma_client.get_or_create_collection(
    name=Config.COLLECTION_NAME, embedding_function=openai_ef
)

## =========================================================================
## FASE 1 - Lettura Files, Chunking e Sincronizzazione
## =========================================================================
documents_dir = Config.DOCUMENTS_DIR 

documents = []
metadatas = []
ids = []

if not os.path.exists(documents_dir):
    os.makedirs(documents_dir)

# Controllo i file già presenti nel DB per evitare duplicati
existing_metadatas = collection.get(include=["metadatas"])["metadatas"] if collection.count() > 0 else []
indexed_files = {meta["source"] for meta in existing_metadatas if "source" in meta}

for filename in os.listdir(documents_dir):
    if filename.endswith(".txt"):
        
        if filename in indexed_files:
            continue
            
        print(f"📦 Nuovo file rilevato. Indicizzazione in corso: {filename}")
        with open(os.path.join(documents_dir, filename), "r", encoding="utf-8") as file:
            chunks = file.read().replace("\n", ".").split("### ")

            for chunk in chunks:
                if not chunk.isspace() and not chunk == "":
                    documents.append(chunk)
                    metadatas.append({"source": filename})
                    guid = str(uuid.uuid4())
                    ids.append(guid)

if documents:
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"✅ Sincronizzazione completata! Aggiunti {len(documents)} nuovi frammenti.")
else:
    print(f"✨ Database aggiornato! Caricati {collection.count()} frammenti totali.")


## =========================================================================
## FASE 3 - CHAT INTERFACCIA (Chainlit + OpenAI)
## =========================================================================

@cl.on_chat_start
async def on_chat_start():
    # Definisco le istruzioni di sistema per il comportamento dell'assistente
    cl.user_session.set(
        "messages",
        [
            {
                "role": "system",
                "content": "Sei un assistente specializzato nel mondo HR, rispondi in modo professionale, sintetico e pragmatico. Il tuo ruolo è individuare il candidato ideale rispetto alle richieste dell'utente basandoti esclusivamente sui CV forniti nel contesto.",
            }
        ],
    )
    await cl.Message(content="Ciao! Sono il tuo assistente HR. Chiedimi pure informazioni sui candidati.").send()


@cl.on_message
async def on_message(message: cl.Message):
    # 1. Recupero lo storico dei messaggi
    messages = cl.user_session.get("messages")
    
    # 2. Interrogo ChromaDB per trovare i contesti più rilevanti
    results = collection.query(
        query_texts=[message.content],
        n_results=3  # Recuperiamo i 3 frammenti più pertinenti
    )
    
    # 3. Estraggo il testo trovato dal database
    context = ""
    if results and results['documents'] and len(results['documents'][0]) > 0:
        context = "\n".join(results['documents'][0])
    
    # 4. Costruiamo il prompt iniettando i dati estratti dai CV (RAG)
    if context:
        prompt_con_contesto = f"Contesto dei CV estratti:\n{context}\n\nRichiesta utente: {message.content}"
    else:
        prompt_con_contesto = message.content

    # Aggiungo la richiesta attuale allo storico
    messages.append({"role": "user", "content": prompt_con_contesto})
    
    # 5. Chiamata reale alle API di OpenAI per generare la risposta
    # (Usiamo 'gpt-4o-mini' che è veloce ed economico, ma puoi cambiarlo in 'gpt-4o')
    response = client_openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.3 # Bassa temperatura per evitare che inventi cose (allucinazioni)
    )
    
    risposta_bot = response.choices[0].message.content
    
    # 6. Puliamo lo storico per i turni successivi (sostituiamo il prompt esteso con il testo pulito dell'utente)
    messages[-1] = {"role": "user", "content": message.content}
    messages.append({"role": "assistant", "content": risposta_bot})
    cl.user_session.set("messages", messages)
    
    # 7. Mostriamo la risposta finale sulla chat di Chainlit
    await cl.Message(content=risposta_bot).send()