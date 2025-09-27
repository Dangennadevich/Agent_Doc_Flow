from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

import logging
import os

logger = logging.getLogger(__name__)  
load_dotenv()

OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY') 
OPENROUTER_API_URL = os.getenv('OPENROUTER_API_URL')

LLM_MODEL_NAME = os.getenv('LLM_MODEL_NAME') 
VLM_MODEL_NAME = os.getenv('VLM_MODEL_NAME') 

vision_llm = ChatOpenAI(
  model=VLM_MODEL_NAME,
  base_url=OPENROUTER_API_URL,
  api_key=OPENROUTER_API_KEY
  )

llm = ChatOpenAI(
  model=LLM_MODEL_NAME, 
  base_url=OPENROUTER_API_URL,
  api_key=OPENROUTER_API_KEY
  )

logger.info(f'Connect to {OPENROUTER_API_URL}.\nUsed LLM: {LLM_MODEL_NAME}\nUsed VLM: {VLM_MODEL_NAME}')