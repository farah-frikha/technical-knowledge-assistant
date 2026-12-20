from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "Docker allows applications to run in isolated containers.",
    "Containers provide application isolation.",
    "Python is a programming language."
]

embeddings = model.encode(sentences)

similarity_1 = cos_sim(embeddings[0], embeddings[1])
similarity_2 = cos_sim(embeddings[0], embeddings[2])

print("Docker vs Containers:", similarity_1.item())
print("Docker vs Python:", similarity_2.item())