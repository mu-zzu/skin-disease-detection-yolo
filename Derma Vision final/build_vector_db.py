import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = []
sources = []

for file in os.listdir("knowledge_base"):
    if file.endswith(".txt"):
        with open(f"knowledge_base/{file}", "r", encoding="utf-8") as f:
            texts.append(f.read().strip())
            sources.append(file)

embeddings = model.encode(texts)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, "vector_db.index")

with open("metadata.pkl", "wb") as f:
    pickle.dump((texts, sources), f)

print("✅ Vector database created successfully")
