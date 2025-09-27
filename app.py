from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import START, StateGraph, END
from langchain_core.messages import HumanMessage

from IPython.display import Image, display

from tools import extract_text, generate_structured_json
from agent_dataclasses import AgentState
from logging_config import setup_logging
from assistant import assistant

import logging
import os

setup_logging() 
logger = logging.getLogger(__name__)  

# Aggregate tools
tools = [
    extract_text,
    generate_structured_json
]

# Create graph
workflow = StateGraph(AgentState)

workflow.add_node("assistant", assistant)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "assistant")
workflow.add_conditional_edges(
    "assistant",
    tools_condition, # If the last message (result) from the assistant is a function call -> tools_condition directs to tools, otherwise to END
)
workflow.add_edge("tools", "assistant")
workflow.add_edge("tools", END)

# compile graph
react_graph = workflow.compile()

# Show the butler's thought process
# display(Image(react_graph.get_graph(xray=True).draw_mermaid_png()))

message_user = (
    "Тебе предоставляется трудовая справка кандидата в виде фотографии. "
    "Выведи требуемые данные о работе сотрудника."
)

def call_workflow() -> None:
    '''Wait user input, then call workflow to extract.'''
    
    path = ''

    while not os.path.isfile(path):
        path = input('Путь к справше СТД-Р: ')
        logger.info(f'Введен путь: {path}')

        if not os.path.isfile(path):
            logger.error('Не является файлом, попробуем еще раз!')
        else:
            logger.info('Начинаем обработку!')

    messages = [HumanMessage(content=message_user)]
    messages = react_graph.invoke({"messages": messages, "input_file": path})

    # Show the messages
    print('\n\n\n')
    for m in messages['messages']:
        m.pretty_print()

if __name__ == "__main__":
    call_workflow()

