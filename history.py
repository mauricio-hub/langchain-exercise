from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)

messages = [
    SystemMessage(
        content="You are an IT support assistant. "
        "Provide concise and practical answers."
    )
]

""" 
- messages: almacena el historial de conversación.
- while True: mantiene activo nuestro asistente.
- messages.append(): guarda las preguntas y respuestas. esto mantiene el historial de la conversacion
- model.invoke(messages): envía todo el historial al modelo para mantener el contexto.

"""

while True:
    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    messages.append(HumanMessage(content=user_input))

    response = model.invoke(messages)

    messages.append(response)

    print(f"\nAssistant: {response.text}")