
import streamlit as st
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

index = faiss.read_index("gitam_index.faiss")

with open("documents.pkl","rb") as f:
    documents = pickle.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")

st.title("🎓 GITAM UNIVERSITY CHATBOT")
st.write("Ask anything about GITAM University")

query = st.text_input("Your question")

if query:
    q_embed = model.encode([query])
    D,I = index.search(np.array(q_embed),k=1)
    answer = documents[I[0][0]]
    st.success(answer)
