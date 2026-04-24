import os
import requests
import pdfplumber

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


# -----------------------------
# File settings
# -----------------------------
IPC_FILE = "Indian_Penal_Code.pdf"

# Optional download link (may not always work)
IPC_URL = "https://www.indiacode.nic.in/bitstream/123456789/4216/1/IPC1860.pdf"


# -----------------------------
# Download PDF (optional)
# -----------------------------
def download_pdf(url, filename):
    print("Downloading Indian Penal Code document...")

    try:
        response = requests.get(url)

        if response.status_code != 200:
            print("Failed to download PDF. Please download manually.")
            return

        with open(filename, "wb") as f:
            f.write(response.content)

        print("Download complete.")

    except Exception as e:
        print("Download error:", e)


# Download only if file not present
if not os.path.exists(IPC_FILE):
    download_pdf(IPC_URL, IPC_FILE)


# -----------------------------
# Extract text from PDF
# -----------------------------
def extract_text(pdf_path):

    print("Extracting text from PDF...")

    text = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text


ipc_text = extract_text(IPC_FILE)


# -----------------------------
# Split text into chunks
# -----------------------------
print("Splitting text...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

ipc_chunks = text_splitter.split_text(ipc_text)


# -----------------------------
# Create embeddings
# -----------------------------
print("Creating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_texts(ipc_chunks, embeddings)


# -----------------------------
# Chatbot
# -----------------------------
def ipc_chatbot():

    print("\n⚖ Indian Penal Code Chatbot")
    print("Type 'exit' to stop")

    while True:

        query = input("\nAsk your IPC question: ")

        if query.lower() == "exit":
            print("Goodbye!")
            break

        docs = vector_store.similarity_search(query, k=2)

        print("\nRelevant IPC Information:\n")

        for doc in docs:
            print(doc.page_content[:600])
            print("\n--------------------------")


# -----------------------------
# Run program
# -----------------------------
if __name__ == "__main__":
    ipc_chatbot()