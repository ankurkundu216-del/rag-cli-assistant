from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

response = client.embeddings.create(
    input=["I Love Dogs", "I Love Sexy Girls", "He is a good coder"],
    model="nomic-embed-text"
)

for i, emb in enumerate(response.data):
    print(f"Embeddings {i} length: {len(emb.embedding)}")
    print(emb.embedding[:5])