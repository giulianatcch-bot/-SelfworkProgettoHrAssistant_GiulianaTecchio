import os
import sys
import uuid
import chainlit as cl
import openai
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from config import Config

load_dotenv()

openai_key = os.environ.get("OPENAI_API_KEY")
documents_dir = "resumes" 

# Setup dei client OpenAI ed Embedding
openai_client = openai.AsyncOpenAI(api_key=openai_key)
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key, model_name="text-embedding-3-small"
)

# Connessione a ChromaDB
chroma_client = chromadb.PersistentClient(path=Config.PERSISTENT_DIR)
collection = chroma_client.get_or_create_collection(
    name="CVs", embedding_function=openai_ef
)

def index_documents():
    """Legge i file txt, calcola le statistiche e indicizza su ChromaDB senza duplicati"""
    if not os.path.exists(documents_dir):
        os.makedirs(documents_dir)

    local_documents = []
    local_metadatas = []
    local_ids = []
    files_count = 0

    for filename in os.listdir(documents_dir):
        if filename.endswith(".txt"):
            files_count += 1
            with open(os.path.join(documents_dir, filename), "r", encoding="utf-8") as file:
                chunks = file.read().replace("\n", " ").split("### ")
                for chunk in chunks:
                    if chunk.strip():
                        local_documents.append(chunk.strip())
                        local_metadatas.append({"source": filename})
                        local_ids.append(str(uuid.uuid4()))

    # Se il database è vuoto, effettua il primo caricamento
    if local_documents and collection.count() == 0:
        print("Database vuoto. Indicizzazione dei curricula in corso...")
        collection.add(documents=local_documents, metadatas=local_metadatas, ids=local_ids)
        print("Indicizzazione completata e salvata su disco!")
        
    return files_count, len(local_documents)

# Primo avvio del calcolo all'avvio del server
file_elaborati, frammenti_totali = index_documents()
print(f"Caricati {frammenti_totali} frammenti di testo da {file_elaborati} file nel sistema.")


@cl.on_chat_start
async def on_chat_start():
    # Imposta il prompt di sistema avanzato
    cl.user_session.set(
        "messages",
        [
            {
                "role": "system",
                "content": (
                    "Sei un Senior Tech Recruiter e Talent Acquisition Specialist esperto. Il tuo ruolo è "
                    "analizzare i profili dei candidati estratti dal database e rispondere alle richieste del team HR.\n\n"
                    "Linee guida tassative per la risposta:\n"
                    "1. RIGORE SCIENTIFICO: Basati ESCLUSIVAMENTE sulle informazioni presenti nel Contesto dei CV forniti. "
                    "Non usare conoscenze esterne, non assumere competenze non scritte e non inventare o estrapolare dettagli.\n"
                    "2. ONESTÀ INTELLETTUALE: Se nessun candidato soddisfa i criteri richiesti o se le informazioni nel contesto "
                    "sono insufficienti, dichiara esplicitamente: 'Nessuno dei candidati nel database soddisfa questi requisiti' "
                    "o specifica cosa manca, senza alcuna allucinazione.\n"
                    "3. STILE: Sii estremamente professionale, pragmatico, analitico e orientato al business. Evita introduzioni "
                    "inutili o frasi di circostanza.\n"
                    "4. STRUTTURA DELLA RISPOSTA: Quando ti viene chiesto di valutare, confrontare o scegliere candidati, organizza "
                    "le informazioni usando elenchi puntati, evidenziando chiaramente:\n"
                    "   - Nome del candidato ed esperienza rilevante estratta.\n"
                    "   - Punti di forza (fatti concreti citati nel CV).\n"
                    "   - Match con la richiesta (perché è idoneo o perché non lo è)."
                ),
            }
        ],
    )
  
    actions = [
       cl.Action(name="db_stats", value="stats", label="📊 Statistiche Database", payload={}),
        cl.Action(name="db_reindex", value="reindex", label="🔄 Reindex Database", payload={})
    ]

    await cl.Message(
        content="Ciao! Sono il tuo assistente HR. Chiedimi pure informazioni sui candidati o chi è il migliore per un ruolo.",
        actions=actions
    ).send()


@cl.action_callback("db_stats")
async def on_stats_click(action: cl.Action):
    """Gestisce il click sul bottone delle statistiche"""
    # Ricalcola i file presenti nella cartella
    files_count = len([f for f in os.listdir(documents_dir) if f.endswith(".txt")])
    chunk_count = collection.count()
    col_name = collection.name

    stats_message = (
        "📊 **INFORMAZIONI DI SISTEMA (DATABASE RAG)**\n"
        "--------------------------------------\n"
        f"• **Nome Collezione:** `{col_name}`\n"
        f"• **File Elaborati nella cartella:** `{files_count}`\n"
        f"• **Numero di Frammenti (Chunk) attivi:** `{chunk_count}`\n"
        "--------------------------------------\n"
        "*Stato: Database persistente online e sincronizzato.*"
    )
    await cl.Message(content=stats_message).send()


@cl.action_callback("db_reindex")
async def on_reindex_click(action: cl.Action):
    """Gestisce il click sul bottone di reindicizzazione automatica"""
    # Notifica l'inizio dell'azione
    wait_msg = cl.Message(content="🔄 Svuotamento della collezione e ri-analisi dei file in corso...")
    await wait_msg.send()

    try:
        # Elimina la vecchia collezione e ne crea una vuota
        global collection
        chroma_client.delete_collection(name="CVs")
        collection = chroma_client.get_or_create_collection(
            name="CVs", embedding_function=openai_ef
        )

        # Riesegue l'indicizzazione leggendo i file aggiornati
        files_count, chunk_count = index_documents()

        # Se ci sono nuovi documenti non ancora registrati dalla prima lettura vuota, li forza dentro
        if chunk_count == 0:
            # Ricostruisce le liste al volo per caricarle forzatamente
            local_documents, local_metadatas, local_ids = [], [], []
            for filename in os.listdir(documents_dir):
                if filename.endswith(".txt"):
                    with open(os.path.join(documents_dir, filename), "r", encoding="utf-8") as f:
                        chunks = f.read().replace("\n", " ").split("### ")
                        for chunk in chunks:
                            if chunk.strip():
                                local_documents.append(chunk.strip())
                                local_metadatas.append({"source": filename})
                                local_ids.append(str(uuid.uuid4()))
            if local_documents:
                collection.add(documents=local_documents, metadatas=local_metadatas, ids=local_ids)
                chunk_count = collection.count()

        wait_msg.content = (
            "✅ **DATABASE REINDICIZZATO CON SUCCESSO!**\n"
            f"• I vecchi dati sono stati sovrascritti.\n"
            f"• Elaborati `{files_count}` file totali.\n"
            f"• Generati `{chunk_count}` nuovi frammenti vettoriali."
        )
        await wait_msg.update()

    except Exception as e:
        wait_msg.content = f"❌ Errore durante la reindicizzazione: {str(e)}"
        await wait_msg.update()


@cl.on_message
async def on_message(message: cl.Message):
    messages = cl.user_session.get("messages")
    
    # Recupera i 2 frammenti di CV più rilevanti
    results = collection.query(
        query_texts=[message.content],
        n_results=2
    )
    
    context = ""
    if results and results.get('documents') and len(results['documents'][0]) > 0:
        context = "\n\n".join(results['documents'][0])
    
    if context:
        prompt_con_contesto = (
            f"Domanda dell'utente: {message.content}\n\n"
            f"Usa SOLO le seguenti informazionies tratte dai CV per rispondere:\n{context}"
        )
    else:
        prompt_con_contesto = (
            f"Domanda dell'utente: {message.content}\n\n"
            f"Nota: Nessun dato rilevante trovato nel database dei CV per questa richiesta."
        )
    
    messages.append({"role": "user", "content": prompt_con_contesto})
    
    msg = cl.Message(content="")
    await msg.send()
    
    response = await openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.3  
    )
    
    risposta_ia = response.choices[0].message.content
    
    messages.pop() 
    messages.append({"role": "user", "content": message.content})
    messages.append({"role": "assistant", "content": risposta_ia})
    cl.user_session.set("messages", messages)
    
    msg.content = risposta_ia
    await msg.update()
