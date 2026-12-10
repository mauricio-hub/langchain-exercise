from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    timeout=30,
    max_retries=0
)

orders = {
    "1001": "Delivered",
    "1002": "Pending",
    "1003": "Shipped",
    "1004": "Cancelled"
}


@tool
def get_order_status(order_id: str) -> str:
    """Get the current status of an order by its ID."""

    print(f"\n[Tool] Checking order {order_id}...", flush=True)

    return orders.get(order_id, "Order not found")


agent = create_agent(
    model=model,
    tools=[get_order_status],
    system_prompt=(
        "You are a customer support assistant. "
        "Always use the available tool to check order status. "
        "Never invent order information."
    )
)

print("=== Customer Support Agent ===")
print("Available orders: 1001, 1002, 1003, 1004")
print("Type 'exit' to quit.\n")

while True:
    # Mantiene el agente activo para recibir múltiples consultas.
    question = input("You: ").strip()

    # Finaliza el programa si el usuario escribe "exit".
    if question.lower() == "exit":
        break

    # Ignora las preguntas vacías.
    if not question:
        continue

    try:
        # Muestra el prefijo sin saltar de línea.
        # flush=True fuerza su impresión inmediata.
        print("AI: ", end="", flush=True)

        # Ejecuta el agente y recibe eventos progresivamente,
        # sin esperar a que termine toda su ejecución.
        for chunk in agent.stream(

            # Mensaje de entrada que recibe el agente.
            {"messages": [{"role": "user", "content": question}]},

            # Recibe fragmentos de mensajes y sus metadatos
            # durante la ejecución del agente.
            stream_mode="messages",

            # Utiliza el formato v2 de eventos de Streaming.
            version="v2"
        ):
            # Comprueba que el evento sea de tipo messages.
            if chunk["type"] == "messages":

                # Desempaqueta los datos del evento:
                # token: fragmento del mensaje.
                # metadata: información sobre su origen.
                token, metadata = chunk["data"]

                # Filtra los fragmentos provenientes del nodo
                # del modelo, excluyendo los de las herramientas.
                if metadata.get("langgraph_node") == "model":

                    # Algunos fragmentos contienen metadatos
                    # o llamadas a herramientas, pero no texto.
                    if token.text:

                        # Imprime el texto conforme llega,
                        # sin esperar la respuesta completa.
                        print(token.text, end="", flush=True)

        # Agrega un salto de línea al finalizar la respuesta.
        print("\n")

    # Captura errores de ejecución y permite que el
    # programa continúe recibiendo nuevas consultas.
    except Exception as error:
        print(f"\nError: {error}\n")
