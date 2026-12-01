import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

SAMPLE_REPORT = Path(__file__).parent / "blood_work.txt"


@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)


def extract_values(llm, blood_work: str) -> str:
    extraction_prompt = f"""
You are a medical data extraction assistant.

From the blood report below, extract all test values and classify them
as HIGH, LOW, or NORMAL based on the reference ranges provided.

Format your response as
- Test name: value |status: HIGH/LOW/NORMAL | Reference: reference range

Blood Report:
{blood_work}
"""
    return llm.invoke(extraction_prompt).text


def make_diet_plan(llm, extracted_values: str) -> str:
    diet_prompt = f"""
You are a clinical nutritionist specialising in Kerala cuisine.
Based on the blood report below, write:
1. A short health summary explaining the patient's health condition in simple terms.
2. A short diet plan with only 2 sections: food to include and food to avoid.
Do not include any other information.

Blood work analysis: {extracted_values}
"""
    return llm.invoke(diet_prompt).text


def colour_statuses(text: str) -> str:
    """Show HIGH and LOW in red and NORMAL in green, using Streamlit's colour markdown."""
    colours = {"HIGH": "red", "LOW": "red", "NORMAL": "green"}
    return re.sub(
        r"\b(HIGH|LOW|NORMAL)\b",
        lambda m: f":{colours[m.group(1)]}[**{m.group(1)}**]",
        text,
    )


def read_upload(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


st.set_page_config(page_title="Blood Work Analyser", page_icon="🩸")
st.title("🩸 Blood Work Analyser")
st.caption(
    "Extracts your test values, flags HIGH / LOW / NORMAL results, "
    "and suggests a Kerala-style diet plan."
)

source = st.radio(
    "Blood report source",
    ["Upload a file", "Paste text", "Use sample report"],
    horizontal=True,
)

blood_work = ""
if source == "Upload a file":
    uploaded = st.file_uploader("Upload your report (.txt or .pdf)", type=["txt", "pdf"])
    if uploaded:
        blood_work = read_upload(uploaded)
elif source == "Paste text":
    blood_work = st.text_area("Paste your blood report", height=250)
else:
    blood_work = SAMPLE_REPORT.read_text()

if blood_work.strip():
    with st.expander("Report text"):
        st.text(blood_work)

if st.button("Analyse", type="primary", disabled=not blood_work.strip()):
    llm = get_llm()
    try:
        with st.spinner("Extracting test values..."):
            st.session_state.extracted = extract_values(llm, blood_work)
        with st.spinner("Writing health summary and diet plan..."):
            st.session_state.diet_plan = make_diet_plan(llm, st.session_state.extracted)
    except Exception as e:
        st.error(f"The analysis failed: {e}")

if "extracted" in st.session_state:
    values_tab, diet_tab = st.tabs(["Test values", "Health summary & diet plan"])
    with values_tab:
        st.markdown(colour_statuses(st.session_state.extracted))
    with diet_tab:
        st.markdown(st.session_state.get("diet_plan", ""))

st.divider()
st.caption("This tool is for learning purposes only and is not medical advice. Consult a doctor about your results.")
