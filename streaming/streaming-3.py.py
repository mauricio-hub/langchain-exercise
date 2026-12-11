
import asyncio
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    timeout=30,
    max_retries=0
)

# Asynchronous Streaming

async def main():
    question = "Explain how asynchronous programming works in Python."

    print("AI: ", end="", flush=True)

    async for chunk in model.astream(question):
        print(chunk.text, end="", flush=True)

    print()


if __name__ == "__main__":
    asyncio.run(main())
