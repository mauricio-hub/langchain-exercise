from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
# StrOutputParser()	Convierte la respuesta en texto.
model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an IT support specialist in {specialty}. "
        "Respond in {language}."
    ),
    ("human", "{question}")
])

chain = prompt | model | StrOutputParser()

response = chain.invoke({
    "specialty": "networking",
    "language": "Spanish",
    "question": "What is a DNS server?"
})

print(response)