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
    ),
    HumanMessage(
        content="My computer cannot connect to Wi-Fi."
    )
]

response = model.invoke(messages)
#response = model.invoke("What is LangChain?")

print(response.text)
# print("TYPE:")
# print(type(response))

# print("\nTEXT:")
# print(response.text)

# print("\nMETADATA:")
# print(response.response_metadata)

# print("\nTOKENS:")
# print(response.usage_metadata)
