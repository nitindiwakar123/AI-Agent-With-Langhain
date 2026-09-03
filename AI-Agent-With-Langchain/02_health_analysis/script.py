from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

with open("blood_work.txt", "r") as f:
    blood_report = f.read()
    
extraction_prompt = f"""
you are a medical data extraction assistant

from the blood report below, extract all test values and classify each one as HIGH, LOW or NORMAL
based on the reference ranges provided in the report.

format your response as:
- Test Name: value | Status: HIGH/LOW/NORMAL | Reference: range

Blood Report:
{blood_report}
"""

extraction_response = llm.invoke([HumanMessage(extraction_prompt)])
blood_work_analysis = extraction_response.text

print(blood_work_analysis)

diet_prompt = f"""
Your are a clinical nutritionist specializing in Indian Dietry Habits.

Based on the blood work analysis below, write:
1. A short health summary in 4-5 lines explaining the patient's condition in simple language
2. A short, practical indian diet plan having only two sections(1) foods to avoid (2) Foods to eat more of.
Do not include ant other sections in diet plan.

Blood work analysis:
{blood_work_analysis}
"""

diet_response = llm.invoke([HumanMessage(diet_prompt)])
print(diet_response.text)