import faiss
import pickle
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

device = "cuda" if torch.cuda.is_available() else "cpu"

# Embeddings
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Vector DB
index = faiss.read_index("vector_db.index")
with open("metadata.pkl", "rb") as f:
    texts, sources = pickle.load(f)

# FLAN-T5 BASE (~990MB)
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-base"
).to(device)

def retrieve_context(query):
    query_vec = embed_model.encode([query]).astype("float32")
    _, indices = index.search(query_vec, 1)

    idx = indices[0][0]
    if idx < len(texts):
        return texts[idx]

    return ""

def ask_rag(user_query: str) -> str:
    context = retrieve_context(user_query)

    if not context.strip():
        return "I couldn't find enough medical information to answer that."

    prompt = (
        "You are a medical assistant.\n"
        "Answer using ONLY the medical information below.\n\n"
        f"{context}\n\n"
        f"Question: {user_query}\n"
        "Answer:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            num_beams=4
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()