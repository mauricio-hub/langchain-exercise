from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    timeout=30,
    max_retries=0
)

print("=== Streaming Chat ===")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    try:
        print("AI: ", end="", flush=True)
        
        """ 
        model.stream(question)
        Devuelve un iterador que entrega fragmentos de la respuesta conforme están disponibles.

        No necesitamos esperar a que el modelo termine de generar todo el contenido.
        ¿Qué es un chunk?
        Un chunk es un fragmento de la respuesta. En LangChain se representa mediante un objeto AIMessageChunk.
        """
        """ 
        chunk.text
        Extrae únicamente el contenido textual del fragmento.
        end=""
        Evita que Python agregue un salto de línea después de cada fragmento.
        
        flush=True
        Fuerza a Python a enviar inmediatamente el contenido a la salida de la terminal, sin esperar a que se vacíe el búfer.
        """

        for chunk in model.stream(question):
            print(chunk.text, end="", flush=True)

        print("\n")

    except Exception as error:
        print(f"\nError: {error}\n")