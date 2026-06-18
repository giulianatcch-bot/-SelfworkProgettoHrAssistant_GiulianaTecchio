import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(file).resolve().parent
DATA_DIR = BASE_DIR / "data"
PUBLIC_DIR = BASE_DIR / "public"
AVATARS_DIR = PUBLIC_DIR / "avatars"

# DATA_DIR.mkdir(exist_ok=True)
# AVATARS_DIR.mkdir(parents=True, exist_ok=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = "gpt-4o-mini"  # Il modello che userà il tuo assistente
TEMPERATURE = 0.2 

CHROMA_DB_DIR = str(DATA_DIR / "chroma_db")
EMBEDDING_MODEL = "text-embedding-3-small"
