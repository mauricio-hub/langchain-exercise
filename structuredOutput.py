from dotenv import load_dotenv
from typing import Literal
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)


class SupportTicket(BaseModel):
    category: Literal["network", "hardware", "software", "other"]
    priority: Literal["low", "medium", "high"]
    summary: str = Field(
        description="Brief description of the problem"
    )


structured_model = model.with_structured_output(SupportTicket)

response = structured_model.invoke(
    "My computer cannot connect to the internet "
    "and I have an important meeting in 10 minutes."
)

print(response)
print(type(response))
print(response.model_dump_json(indent=2))


""" 
3. Explicación del código
Componente	¿Qué hace?
BaseModel	Clase base de Pydantic que proporciona validación y serialización.
Literal	Restringe un campo a determinados valores. Pertenece a Python, no a Pydantic.
Field	Permite agregar descripciones, valores por defecto y restricciones.
SupportTicket	Define nuestro contrato de datos o schema.
with_structured_output()	Configura el modelo para generar respuestas siguiendo nuestro schema.
invoke()	Ejecuta la solicitud al LLM.
model_dump_json()	Convierte el objeto Pydantic en un string JSON.
model_dump()	Convierte el objeto Pydantic en un diccionario de Python.

"""