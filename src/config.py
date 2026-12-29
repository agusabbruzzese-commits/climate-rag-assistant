
import os
import ollama


# PostgreSQL configuration
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "climate_rag"),
    "user": os.getenv("DB_USER", "rag_user"),
    "password": os.getenv(
        "DB_PASSWORD",
        "local_dev_password"
    ),
}


# Ollama configuration
OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST",
    "http://localhost:11434"
)

ollama_client = ollama.Client(host=OLLAMA_HOST)
