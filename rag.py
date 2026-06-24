import os
import glob
import requests
from langchain_community.document_loaders import TextLoader, PyPDFLoader, CSVLoader, JSONLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.llms import Ollama
try:
    from langchain_core.prompts import PromptTemplate
except ImportError:
    from langchain.prompts import PromptTemplate

class RAGSystem:
    def __init__(self, kb_dir="knowledge_base", db_dir="chroma_db", model_name="llama3:8b"):
        self.kb_dir = kb_dir
        self.db_dir = db_dir
        self.model_name = model_name
        
        # Initialize fast local embedding model
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = self._initialize_vector_store()
        
    def _initialize_vector_store(self):
        if not os.path.exists(self.db_dir):
            os.makedirs(self.db_dir, exist_ok=True)
            
        # Chroma handles persisting automatically via the directory
        if os.path.exists(os.path.join(self.db_dir, "chroma.sqlite3")):
            return Chroma(persist_directory=self.db_dir, embedding_function=self.embeddings)
        else:
            return self.rebuild_database()
            
    def rebuild_database(self):
        if not os.path.exists(self.kb_dir):
            os.makedirs(self.kb_dir, exist_ok=True)
            return Chroma(persist_directory=self.db_dir, embedding_function=self.embeddings)
            
        documents = []
        for ext, loader_cls in [("*.txt", TextLoader), ("*.csv", CSVLoader), ("*.pdf", PyPDFLoader)]:
            for file_path in glob.glob(os.path.join(self.kb_dir, ext)):
                try:
                    loader = loader_cls(file_path)
                    documents.extend(loader.load())
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    
        if not documents:
            return Chroma(persist_directory=self.db_dir, embedding_function=self.embeddings)
            
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        
        # Re-create and persist the DB
        return Chroma.from_documents(documents=chunks, embedding=self.embeddings, persist_directory=self.db_dir)
        
    def is_ollama_running(self):
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            return response.status_code == 200
        except:
            return False

    def ask(self, query, context_animal=None):
        search_query = f"{context_animal} {query}" if context_animal else query
        
        docs = self.vector_store.similarity_search(search_query, k=3)
        context_texts = "\n\n".join([doc.page_content for doc in docs])
        
        if self.is_ollama_running():
            llm = Ollama(model=self.model_name)
            
            prompt_template = """You are an expert wildlife biologist AI. Use the following pieces of context from our offline knowledge base to answer the user's question. 
            If the answer isn't in the context, you can use your general knowledge, but prioritize the provided facts. Keep answers concise, educational, and engaging.
            
            Context:
            {context}
            
            Question: {question}
            
            Answer:"""
            
            PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
            prompt_text = PROMPT.format(context=context_texts, question=query)
            
            try:
                response = llm.invoke(prompt_text)
                return response
            except Exception as e:
                return self._fallback_response(query, context_texts)
        else:
            return self._fallback_response(query, context_texts)
            
    def _fallback_response(self, query, context):
        if context:
            return f"**(Offline Extraction)**\n\nI found this relevant information in the local knowledge base:\n\n{context}\n\n*Note: Start Ollama (e.g., `ollama run llama3:8b`) to enable AI conversational answers!*"
        else:
            return "No relevant information was found in the local knowledge base, and the Ollama AI service is currently offline."
