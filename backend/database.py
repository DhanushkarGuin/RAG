from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
import os
import shutil

load_dotenv()

api_key = os.getenv("API_KEY")
BASE_DATA_PATH = "C:\Workspace\Projects\RAG\storage"
BASE_CHROMA_PATH ="C:\Workspace\Projects\RAG\chroma"

def main(user_id: str):
    generate_data_store(user_id)

def generate_data_store(user_id):
    documents = load_documents(user_id)
    chunks = split_text(documents)
    save_to_chroma(chunks, user_id)

def load_documents(user_id):
    user_data_path = os.path.join(
        BASE_DATA_PATH,
        user_id
    )
    
    loader = DirectoryLoader(
        user_data_path,
        glob="**/*"
    )
    
    documents = loader.load()
    return documents

def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 300,
        chunk_overlap = 100,
        length_function = len,
        add_start_index = True
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks

def save_to_chroma(chunks: list[Document], user_id):
    user_chroma_path = os.path.join(
        BASE_CHROMA_PATH,
        user_id
    )

    embeddings = GoogleGenerativeAIEmbeddings(
        model = "models/gemini-embedding-001",
        google_api_key = api_key
    )
    
    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory = user_chroma_path
    )
    
    print(f"Saved user {user_id} vectors to {user_chroma_path}.")

if __name__ == "__main__":
    main("user_123")