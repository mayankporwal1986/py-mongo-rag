import google.generativeai as genai
from typing import List, Union
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger
from config.settings import settings


class GoogleAIService:
    def __init__(self):
        # Configure the API key
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.embedding_model = settings.EMBEDDING_MODEL or 'models/embedding-001'
        self.chat_model = settings.CHAT_MODEL or 'gemini-pro'

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_embeddings(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """Generate embeddings for text(s) using Google AI API"""
        try:
            if isinstance(texts, str):
                texts = [texts]

            embeddings = []
            for text in texts:
                # Use embed_content for embeddings
                result = genai.embed_content(
                    model=self.embedding_model,
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])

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

            # Create model instance and generate content
            model = genai.GenerativeModel(self.chat_model)
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=500,
                )
            )

            answer = response.text
            # Note: Google AI doesn't provide token usage in the same way as OpenAI
            # Approximate token count (rough estimate: 1 token ≈ 4 characters)
            tokens_used = len(prompt + answer) // 4

            logger.info(f"Generated answer using approximately {tokens_used} tokens")
            return answer, tokens_used

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise


gemini_service = GoogleAIService()