from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)

@tool
def get_order_status(order_id: int) -> str:
    """Get the current status of an order."""
    orders = {
        101: "pending",
        102: "shipped",
        103: "delivered"
    }

    return orders.get(order_id, "Order not found")


@tool
def get_order_total(order_id: int) -> str:
    """Get the total price of an order."""
    orders = {
        101: 150,
        102: 250,
        103: 350
    }

    if order_id not in orders:
        return "Order not found"

    return f"{orders[order_id]} USD"


agent = create_agent(
    model=model,
    tools=[get_order_status, get_order_total],
    system_prompt=(
        "You are an order management assistant. "
        "Use the available tools to answer questions. "
        "Do not invent information."
    )
)

response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is the status and total price of order 101?"
        }
    ]
}, config={"recursion_limit": 15})

for message in response["messages"]:
    message.pretty_print()
    
    
""" 
Concepto	¿Qué hace?
create_agent()	Construye el agente y administra su ciclo de ejecución.
model	Modelo encargado de tomar decisiones.
tools	Herramientas disponibles para el agente.
system_prompt	Define el comportamiento y las instrucciones del agente.
agent.invoke()	Inicia la ejecución del agente.
recursion_limit	Limita los pasos del grafo para evitar ejecuciones indefinidas.
pretty_print()	Permite visualizar los mensajes y llamadas a herramientas.

"""    