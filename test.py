import os
from dotenv import load_dotenv

load_dotenv()

print("PINECONE_API_KEY loaded:", bool(os.getenv("PINECONE_API_KEY")))