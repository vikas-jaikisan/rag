import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from src.app.utility.llm import llm
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


PG_URI = os.getenv("PG_URI", "postgresql+psycopg2://postgres:postgres@localhost:5432/ragdb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "company_docs")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = PGVector(
    connection=PG_URI,
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
)

class Retrieval_Pipeline:
    def __init__(self):
        self.retriever = vector_store.as_retriever()
    
    def search(self, query: str, k: int = 5):
        # Get documents directly using similarity_search to avoid invoke() issues
        docs = vector_store.similarity_search(query, k=k)
        matches = []
        for doc in docs:
            matches.append({
                "text": doc.page_content,
                "metadata": doc.metadata
            })
        return matches
    
    def answer_query(self, query: str, k: int = 5, synthesize: bool = True):
        matches = self.search(query, k)
        
        if not synthesize or not matches:
            return {"matches": matches}
        
        # Use Gemini for answer synthesis if requested
        try:
            prompt_template = """
            Answer the question based only on the following context:
            {context}
            
            Question: {input}
            
            Answer:
            """
            prompt = PromptTemplate(template=prompt_template, input_variables=["context", "input"])
            context = "\n\n".join([m["text"] for m in matches])
            
            # Simple approach using just the prompt and LLM
            chain_input = {
                "input": query,
                "context": context
            }
            answer = llm.invoke(prompt.format(**chain_input))
            
            return {
                "matches": matches,
                "answer": answer.content if hasattr(answer, 'content') else str(answer)
            }
            
            # If answer is empty or too short, provide a fallback
            if not answer or len(answer.strip()) < 10:
                raise ValueError("LLM generated an insufficient response")
                
            return {
                "matches": matches,
                "answer": answer
            }
        except Exception as e:
            # Provide a fallback answer using the retrieved content
            fallback = f"Error generating LLM response: {str(e)}. Here's the most relevant content: "
            if matches:
                fallback += matches[0]["text"][:200] + "..."
            return {"matches": matches, "answer": fallback}