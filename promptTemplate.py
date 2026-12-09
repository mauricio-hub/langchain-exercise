from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an IT support specialist in {specialty}. "
        "Respond in {language}. "
        "Provide a maximum of {max_steps} steps."
    ),
    ("human", "{question}")
])

messages = prompt.invoke({
    "specialty": "networking",
    "language": "Spanish",
    "max_steps": 3,
    "question": "My computer cannot connect to Wi-Fi."
})

response = model.invoke(messages)

print(response.text)