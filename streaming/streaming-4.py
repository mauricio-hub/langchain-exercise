#Concurrent Streaming

""" 

asyncio.gather()	Ejecuta varias operaciones asíncronas concurrentemente.
*	Desempaqueta los elementos de un iterable como argumentos.
ask_ai()	Función asíncrona que realiza una solicitud y transmite su respuesta.
await	Espera a que las operaciones asíncronas terminen.

"""


import asyncio
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# Initialize the language model
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    timeout=30,
    max_retries=0
)


async def ask_ai(question: str):
    # Display the question
    print(f"\nQuestion: {question}")
    print("AI: ", end="", flush=True)

    # Receive and print response chunks asynchronously
    async for chunk in model.astream(question):
        print(chunk.text, end="", flush=True)

    print("\n")


async def main():
    # Define the questions to process
    questions = [
        "Explain what an API is.",
        "Explain what an AI agent is."
    ]

    # Run both requests concurrently
    await asyncio.gather(
        *(ask_ai(question) for question in questions)
    )


if __name__ == "__main__":
    # Start the asynchronous event loop
    asyncio.run(main())

