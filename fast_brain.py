import json
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

class FastBrainRAG:
    """
    Tier 1 of Lumina: Handles instant vector embedding, summarization, and standard Q&A.
    """
    def __init__(self, provider: str, api_key: str):
        self.embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        
        if provider == "Google Gemini":
            self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0.2)
        elif provider == "OpenAI (ChatGPT)":
            self.llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0.2)
        elif provider == "Anthropic (Claude)":
            self.llm = ChatAnthropic(model="claude-3-haiku-20240307", api_key=api_key, temperature=0.2)
        else:
            raise ValueError("Unsupported LLM Provider selected.")
            
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    def create_database(self, docs):
        logger.info("Building Tier 1 Vector Database...")
        chunks = self.text_splitter.split_documents(docs)
        vector_store = Chroma.from_documents(documents=chunks, embedding=self.embeddings)
        return vector_store

    def generate_instant_summary(self, docs):
        logger.info("Generating concise summary...")
        text = "\n\n".join([doc.page_content for doc in docs[:12]]) 
        prompt = f"""
        You are Lumina. Summarize the following educational content concisely. 
        Focus ONLY on the most critical information.
        Use a bulleted list for 3 key takeaways.
        
        Content:
        {text}
        """
        response = self.llm.invoke(prompt)
        return response.content

    def generate_quiz(self, docs):
        """Generates a structured JSON quiz so the frontend can render it interactively."""
        logger.info("Generating interactive JSON quiz...")
        text = "\n\n".join([doc.page_content for doc in docs[:12]]) 
        
        # We explicitly instruct the LLM to return JSON so we can parse it in app.py
        prompt = f"""
        Based ONLY on the text below, generate a 3-question multiple-choice quiz.
        You MUST output the quiz strictly in the following JSON array format, and nothing else:
        [
            {{
                "question": "The question text?",
                "options": ["Option 1", "Option 2", "Option 3", "Option 4"],
                "answer": "Option 2",
                "explanation": "Brief explanation of why this is correct."
            }}
        ]
        
        Text:
        {text}
        """
        response = self.llm.invoke(prompt)
        content = response.content.strip()
        
        # Clean up the response in case the LLM wraps it in markdown code blocks
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
            
        return content.strip()

    def chat(self, user_query, vector_store):
        retriever = vector_store.as_retriever(search_kwargs={"k": 3}) 
        
        system_prompt = (
            "You are Lumina, a concise study assistant. "
            "Use the provided context to answer. If not in context, say 'Not covered'. "
            "Keep answers brief and factual to save tokens.\n\n"
            "Context:\n{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        
        response = rag_chain.invoke({"input": user_query})
        return response["answer"]