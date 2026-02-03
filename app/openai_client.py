from openai import OpenAI
from .config import OPENAI_API_KEY
def get_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set. Create backend/.env")
    return OpenAI(api_key=OPENAI_API_KEY)
