from langchain_core.output_parsers.json import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain.tools import tool

from typing import Dict, Any

from agent_dataclasses import EmployeeData
from models import llm, vision_llm

import logging
import base64

logger = logging.getLogger(__name__)  

@tool
def extract_text(img_path: str) -> str:
    """
    Extract text from an image file using a multimodal model.

    Args:
        img_path: A local image file path (strings).

    Returns:
        A single string containing the concatenated text extracted from each image.
    """
    logger.info('|Call extract_text|')
    all_text = ""
    try:
        
        # Получим изображение
        with open(img_path, "rb") as image_file:
            image_bytes = image_file.read()

        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        # Подготовим промпт включая фотографию в формате base64
        message = [
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            "Extract all the text from this image. "
                            "Return only the extracted text, no explanations."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        },
                    },
                ]
            )
        ]

        # Call the vision-capable model
        response = vision_llm.invoke(message)

        # Append extracted text
        all_text += response.content + "\n\n"
        logger.info('|END extract_text|')

        return all_text.strip()
    except Exception as e:
        # You can choose whether to raise or just return an empty string / error message
        error_msg = f"Error extracting text: {str(e)}"
        logger.error(error_msg)
        logger.info('|END extract_text|')
        return ""

@tool
def generate_structured_json(extracted_text: str) -> Dict[str, Any]:
    """
    Generate structured JSON from extracted text using LLM.

    Args:
        extracted_text (str): The extracted text from the document to process
        
    Returns:
        Dict[str, Any]: Structured data in JSON format with employee information
    """
    logger.info('|Call generate_structured_json|')
    try:
        # Escape the quotes so they don't close
        extracted_text = extracted_text.replace('"', '\"')

        # Create parser gor structure outpoot
        parser = JsonOutputParser(pydantic_object=EmployeeData)
        
        # Create prompt for generate JSON
        prompt = ChatPromptTemplate.from_template(
            """Извлеки информацию о сотруднике из текста справки и верни в формате JSON.
            
            **Текст справки:**
            {text}
            
            **Инструкция к ответу:**
            {format_instructions}
            
            Верни ТОЛЬКО валидный JSON без дополнительных объяснений."""
        )
        
        # Create langchain chain
        chain = prompt | llm | parser
        
        result = chain.invoke({
            "text": extracted_text,
            "format_instructions": parser.get_format_instructions()
        })
        
        logger.info('|END generate_structured_json|')

        return result

    except Exception as e:
        logger.error('|Call generate_structured_json| ERROR ' + f"Ошибка генерации JSON: {str(e)}")
        logger.info('|END generate_structured_json|')
        return {"error": f"Ошибка генерации JSON: {str(e)}"}
