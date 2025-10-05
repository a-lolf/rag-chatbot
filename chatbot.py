import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# Load FAISS index and answers
index = faiss.read_index("faq_index.bin")
answers = np.load("answers.npy", allow_pickle=True)
model = SentenceTransformer('all-MiniLM-L6-v2')
generator = pipeline("text-generation", model="distilgpt2")

# Query function
def answer_query(query, k=1):
    query_embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, k)
    retrieved_answer = answers[indices[0][0]]
    prompt = f"Question: {query}\nAnswer: {retrieved_answer}\nRefine this answer:"
    response = generator(prompt, max_length=100, num_return_sequences=1)[0]["generated_text"]
    return response

# Test query
print(answer_query("What is AI about?"))