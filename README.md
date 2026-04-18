!pip install PyPDF2 sentence-transformers scikit-learn langchain

from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ===== Step 1: Upload PDF =====
from google.colab import files
uploaded = files.upload()

pdf_path = list(uploaded.keys())[0]

# ===== Step 2: Extract text =====
text = ""
pdf_reader = PdfReader(pdf_path)
for page in pdf_reader.pages:
    text += page.extract_text()

# ===== Step 3: Split into chunks =====
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n"],
    chunk_size=200,
    chunk_overlap=150,
    length_function=len,
)
chunks = text_splitter.split_text(text)

# ===== Step 4: Embeddings =====
hf_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
chunk_embeddings = hf_model.encode(chunks)

# ===== Step 5: Question-Answer Loop =====
def ask_question(question):
    question_embedding = hf_model.encode([question])
    similarities = cosine_similarity(question_embedding, chunk_embeddings)[0]
    top_match_idx = np.argmax(similarities)
    return chunks[top_match_idx]

print("✅ PDF processed! Now you can ask questions.")
print("Type 'exit' to stop.")

while True:
    user_question = input("\nAsk your question: ")
    if user_question.lower() == "exit":
        break
    answer = ask_question(user_question)
    print("💡 Response:", answer)
