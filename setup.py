import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Initialize sample FAQ dataset
data = {
    "question": ["What is AI?", "How does NLP work?", "What is RAG?"],
    "answer": ["AI is the simulation of human intelligence in machines.", 
               "NLP enables machines to understand and generate human language.", 
               "RAG combines retrieval and generation for context-aware responses."]
}
df = pd.DataFrame(data)
df.to_csv("data/faq_data.csv", index=False)

# Load sentence transformer model for embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')