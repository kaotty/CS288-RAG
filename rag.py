import time
from retriever import VectorRetriever
from llm import call_llm

class RAGModel:
    def __init__(self, corpus_path: str = 'data/eecs_corpus.json', embedder_name: str = 'BAAI/bge-small-en-v1.5'):
        self.retriever = VectorRetriever(corpus_path, embedder_name)

    def build_system_prompt(self, chunks: list) -> str:
        extended_chunks = []
        for i, chunk in enumerate(chunks):
            extended_chunks.append(f"[Document {i} from {chunk['url']}]\n{chunk['text']}")
        
        retrieved_information = "\n\n".join(extended_chunks)
        system_prompt = f"""You are a helpful assistant for the UC Berkeley EECS department.
Please answer the user's question based strictly on the retrieved information. 
If the context does not contain the answer, politely say "I don't know based on the provided context." Do not guess or use outside knowledge.

Retrieved Information:
---------------------
{retrieved_information}
---------------------
"""
        return system_prompt

    def predict(self, query: str) -> str:
        chunks = self.retriever.search(query, top_k=3)
        system_prompt = self.build_system_prompt(chunks)

        answer = call_llm(
            query=query,
            system_prompt=system_prompt,
            model="meta-llama/llama-3.1-8b-instruct"
        )
        
        return answer