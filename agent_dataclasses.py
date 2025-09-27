from typing import TypedDict, Annotated, Optional, List, Optional
from pydantic import BaseModel, Field
from datetime import date
from enum import Enum

from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

class AgentState(TypedDict):
    # The document provided
    input_file: Optional[str]  # Contains file path (PDF/PNG)
    messages: Annotated[list[AnyMessage], add_messages]
    structured_data: Optional[dict]
    
class RecordType(str, Enum):
    HIRING = "прием"
    TRANSFER = "перевод"
    TERMINATION = "увольнение"

class EmploymentRecord(BaseModel):
    record_type: RecordType = Field(description="Тип записи: прием, перевод, увольнение")  # ← Изменили имя
    insert_date: date = Field(description="Дата записи")
    position: Optional[str] = Field(description="Трудовая функция (должность)")
    order_number: Optional[str] = Field(description="Номер приказа")
    
class EmployeeData(BaseModel):
    employee_name: str = Field(description="ФИО сотрудника")
    company: str = Field(description="Компания-работодатель")
    records: List[EmploymentRecord] = Field(description="Список записей о приеме, переводе, увольнении")