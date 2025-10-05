import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load dataset
df = pd.read_csv("data/faq_data.csv")
questions = df["question"].tolist()
answers = df["answer"].tolist()

# Generate embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(questions, convert_to_numpy=True)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index and answers
faiss.write_index(index, "faq_index.bin")
np.save("answers.npy", answers)