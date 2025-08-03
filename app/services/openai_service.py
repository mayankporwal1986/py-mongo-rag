import openai
from typing import List, Union
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger
from config.settings import settings


class OpenAIService:
    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
        self.embedding_model = settings.EMBEDDING_MODEL
        self.chat_model = settings.CHAT_MODEL

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_embeddings(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """Generate embeddings for text(s) using OpenAI API"""
        try:
            if isinstance(texts, str):
                texts = [texts]

            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=texts,
                encoding_format="float"
            )

            embeddings = [data.embedding for data in response.data]
            logger.info(f"Generated embeddings for {len(texts)} texts")
            return embeddings

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_answer(self, query: str, context_chunks: List[str]) -> tuple[str, int]:
        """Generate answer based on context chunks"""
        try:
            # Format context for the prompt
            context = "\n\n".join([f"CHUNK {i + 1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])

            prompt = f"""You are an AI assistant that answers questions based solely on the provided document context. 
Follow these rules strictly:

1. ONLY use information from the provided context chunks below
2. If the answer cannot be found in the context, respond with "I cannot find this information in the provided documents"
3. Be specific and cite which chunk the information comes from when possible
4. Provide direct, accurate answers without speculation
5. If multiple chunks contain relevant information, synthesize them coherently

CONTEXT CHUNKS:
{context}

QUESTION: {query}

ANSWER:"""

            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system",
                     "content": "You are a helpful assistant that answers questions based only on provided context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=500
            )

            answer = response.choices[0].message.content
            tokens_used = response.usage.total_tokens

            logger.info(f"Generated answer using {tokens_used} tokens")
            return answer, tokens_used

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise


openai_service = OpenAIService()