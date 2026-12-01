from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

# llm = ChatGoogleGenerativeAI(model="gemma-4-31b-it
# ",temperature=0.7,max_output_tokens=256)

# llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
#                  temperature=0,
#                    max_output_tokens=256)

llm = ChatGroq(model="qwen/qwen3.8-27b",reasoning_format="parsed",temperature=0)
prompt = "Create a name and a tagline for a bookstore that specializes in literary fiction novels."
response = llm.invoke([
    ["system", "You are a helpful assistant who gives anwers in one line of maximum 30 words."],
    ["human", prompt]
])
print(response.text)