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

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    # Prepare the DB with Gemini Embeddings
    # Match the model used in your database.py script!
    embedding_function = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",  google_api_key = api_key)
    
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Search the DB.
    # We use a lower threshold (0.4-0.6) because Google's similarity scores 
    # are calculated differently than OpenAI's.
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    
    if len(results) == 0 or results[0][1] < 0.5:
        print(f"Unable to find matching results (Score: {results[0][1] if results else 'N/A'}).")
        return

    # Combine context from matching chunks
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    
    # Initialize Gemini 2.5 Flash
    # Temperature 0 is usually best for RAG to prevent "hallucinations"
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, google_api_key = api_key)
    
    # Use invoke instead of predict (predict is being deprecated in newer LangChain)
    response = model.invoke(prompt)
    response_text = response.content

    # Extract sources
    sources = [doc.metadata.get("source", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)

if __name__ == "__main__":
    main()