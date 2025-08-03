import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    # MongoDB Configuration
    MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "document_processor")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "DocumentEmbedding")

    # OpenAI Configuration
    # OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    # EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    # CHAT_MODEL: str = os.getenv("CHAT_MODEL", "gpt-3.5-turbo")

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    CHAT_MODEL: str = os.getenv("CHAT_MODEL", "gemini-2.5-flash")

    # File Upload Configuration
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", "52428800"))  # 50MB
    ALLOWED_EXTENSIONS: list = [".pdf", ".doc", ".docx", ".txt"]

    # Chunking Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Vector Search Configuration
    VECTOR_INDEX_NAME: str = os.getenv("VECTOR_INDEX_NAME", "vector_index")
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))

    class Config:
        env_file = ".env"


settings = Settings()