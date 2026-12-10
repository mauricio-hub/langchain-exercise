from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

# Carga las variables de entorno (API Key)
load_dotenv()

# Configura el modelo LLM
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0  # Reduce la aleatoriedad de las respuestas
)

# Simula una base de datos de productos
products = {
    "laptop": {"price": 800, "stock": 5},
    "monitor": {"price": 250, "stock": 12},
    "keyboard": {"price": 50, "stock": 0}
}


# Convierte la función en una herramienta del agente
@tool
def get_product_price(product: str) -> str:
    """Get the price of a product."""

    # Busca el producto convirtiendo su nombre a minúsculas
    item = products.get(product.lower())

    # Valida si el producto existe
    if not item:
        return "Product not found"

    # Retorna el precio del producto
    return f"{item['price']} USD"


# Herramienta para consultar el inventario
@tool
def get_product_stock(product: str) -> str:
    """Get the available stock of a product."""

    # Busca el producto en la base de datos
    item = products.get(product.lower())

    # Valida si el producto existe
    if not item:
        return "Product not found"

    # Retorna la cantidad disponible
    return f"{item['stock']} units available"


# Crea el almacenamiento del estado en memoria RAM
memory = InMemorySaver()

# Crea y configura el agente
agent = create_agent(

    # Modelo encargado de tomar decisiones
    model=model,

    # Herramientas que el agente puede utilizar
    tools=[get_product_price, get_product_stock],

    # Instrucciones que definen el comportamiento del agente
    system_prompt=(
        "You are a product sales assistant. "
        "Use tools to provide accurate information. "
        "Never invent prices or stock."
    ),

    # Permite guardar y recuperar el estado de la conversación
    checkpointer=memory
)

# Configuración de ejecución del agente
config = {
    "configurable": {

        # Identificador único de la conversación
        "thread_id": "conversation-1"
    },

    # Limita los pasos de ejecución del grafo
    "recursion_limit": 15
}

# Mantiene abierta la conversación con el usuario
while True:

    # Captura la pregunta del usuario desde la consola
    question = input("\nYou: ")

    # Finaliza el programa si el usuario escribe exit
    if question.lower() == "exit":
        break

    # Ejecuta el agente con la pregunta del usuario
    response = agent.invoke(
        {
            "messages": [
                {
                    # Identifica al usuario como autor del mensaje
                    "role": "user",

                    # Contenido del mensaje
                    "content": question
                }
            ]
        },

        # Utiliza la misma conversación y recupera su estado
        config=config
    )

    # Obtiene e imprime únicamente el texto de la respuesta final
    print(f"\nAgent: {response['messages'][-1].text}")