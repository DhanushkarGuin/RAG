import argparse
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI # Use ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables (GOOGLE_API_KEY)
load_dotenv()

api_key = os.getenv("API_KEY")

BASE_CHROMA_PATH = "C:\Workspace\Projects\RAG\chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "user_id",
        type=str
    )
    parser.add_argument(
        "query_text",
        type=str
    )
    args = parser.parse_args()
    
    user_id = args.user_id
    query_text = args.query_text
    
    user_chroma_path = os.path.join(BASE_CHROMA_PATH, user_id)
    
    embedding_function = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key = api_key
    )
    
    db = Chroma(
        persist_directory = user_chroma_path,
        embedding_function = embedding_function
    )
    
    results = db.similarity_search_with_relevance_scores(
        query_text,
        k=3
    )
    
    if not results or results[0][1] < 0.5:
        print("No relevant resources found")
        return
    
    context_text = "\n\n---\n\n".join(
        [doc.page_content for doc, _ in results]
    )
    
    prompt = ChatPromptTemplate.from_template(
        PROMPT_TEMPLATE
    ).format(
        context = context_text,
        question = query_text
    )
    
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature = 0,
        google_api_key = api_key
    )
    
    response = model.invoke(prompt)
    
    sources = [doc.metadata.get("source") for doc,_ in results]
    
    print("\nAnswer:\n", response.content)
    print("\nSources:", sources)

def ask_user_question(user_id, query_text):
    user_chroma_path = os.path.join(BASE_CHROMA_PATH, user_id)

    embedding_function = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    db = Chroma(
        persist_directory=user_chroma_path,
        embedding_function=embedding_function
    )

    results = db.similarity_search_with_relevance_scores(query_text, k=3)

    if not results:
        return "No relevant information found."

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in results])

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).format(
        context=context_text,
        question=query_text
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=api_key
    )

    return model.invoke(prompt).content

if __name__ == "__main__":
    main()
    