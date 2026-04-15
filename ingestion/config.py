import os

# Prof. Abramson's YouTube channel ID
CHANNEL_ID = "HenryAbramsonPhD"  # resolves via @handle lookup

# Chunking settings
CHUNK_SIZE = 400       # tokens per chunk (approx)
CHUNK_OVERLAP = 50     # token overlap between chunks

# Pinecone settings
PINECONE_INDEX_NAME = "abramson-lectures"
PINECONE_DIMENSION = 384   # all-MiniLM-L6-v2 output dimension

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Data paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
VIDEOS_FILE = os.path.join(DATA_DIR, "videos.json")
TRANSCRIPTS_DIR = os.path.join(DATA_DIR, "transcripts")
