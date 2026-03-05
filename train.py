

import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Read knowledge file
with open("gitam_knowledge.txt","r",encoding="utf-8") as f:
    text = f.read()

# Split by empty lines instead of line-by-line
documents = [doc.strip() for doc in text.split("\n\n") if doc.strip()]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(documents)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

faiss.write_index(index,"gitam_index.faiss")

with open("documents.pkl","wb") as f:
    pickle.dump(documents,f)

print("Training completed successfully!")