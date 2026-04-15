"""
Quick test to verify Groq and Pinecone API keys are working.
Run: python test_connections.py
"""

from dotenv import load_dotenv
load_dotenv()

import os

def test_groq():
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=20,
        messages=[{"role": "user", "content": "Say 'Groq works!' and nothing else."}],
    )
    print(f"✓ Groq: {response.choices[0].message.content.strip()}")

def test_pinecone():
    from pinecone import Pinecone
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    indexes = pc.list_indexes()
    print(f"✓ Pinecone: connected (indexes: {[i.name for i in indexes] or 'none yet'})")

print("Testing connections...\n")
try:
    test_groq()
except Exception as e:
    print(f"✗ Groq failed: {e}")

try:
    test_pinecone()
except Exception as e:
    print(f"✗ Pinecone failed: {e}")
