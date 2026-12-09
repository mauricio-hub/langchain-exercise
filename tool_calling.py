from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0,
    timeout=20,
    max_retries=0
)

@tool
def get_order_status(order_id: int) -> str:
    """Get the current status of an order by its ID."""
    orders = {
        101: "Delivered",
        102: "Pending",
        103: "Shipped"
    }

    return orders.get(order_id, "Order not found")


model_with_tools = model.bind_tools([get_order_status])

messages = [
    HumanMessage(content="What is the status of order 101,102 and 103?")
]

# 1. El modelo decide qué herramienta utilizar
response = model_with_tools.invoke(messages)
messages.append(response)

# 2. Ejecutamos la herramienta
for tool_call in response.tool_calls:
    result = get_order_status.invoke(tool_call)
    messages.append(result)

    print("Tool result:", result.content)

# 3. El modelo interpreta el resultado
final_response = model_with_tools.invoke(messages)

print("AI response:", final_response.content)

""" 
@tool
Es un decorador que convierte una función de Python en una herramienta compatible con LangChain.

LangChain utiliza el nombre, los tipos de los parámetros y el docstring de la función para construir su esquema.

El docstring es importante porque le permite al modelo entender para qué sirve la herramienta.
bind_tools()
Le comunica al modelo qué herramientas tiene disponibles.

"""