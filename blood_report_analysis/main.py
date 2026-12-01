from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from typer import prompt
load_dotenv()



llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
                 temperature=0)

with open(Path(__file__).parent / "blood_work.txt", "r") as file:
    blood_work = file.read()
extraction_prompt = f"""
You are a medical data extraction assistant.

From the blood report below, extract all test values and classify them
as HIGH, LOW, or NORMAL based on the reference ranges provided.

Format your response as 
- Test name: value |status: HIGH/LOW/NORMAL | Reference: reference range

Blood Report:
{blood_work}
"""
# prompt = "Create a name and a tagline for a bookstore that specializes in literary fiction novels."
response = llm.invoke(
   extraction_prompt
)
extracted_values = response.text

diet_prompt = f"""
You are a clinical nutritionist specialising in Kerala cuisine.
Based on the blood report below, write:
1. A short health summary explaining the patient's health condition in simple terms.
2. A short diet plan with only 2 sections: food to include and food to avoid.
Do not include any other information.

Blood work analysis: {extracted_values}
"""
response = llm.invoke(diet_prompt)
diet_plan = response.text
print("Diet Plan:\n", diet_plan)