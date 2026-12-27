import os
import json
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)


def generate_followup_questions(
    symptom, prediction, make, model, year, transmission_type="Not specified"
):

    prompt = f"""
    You are AutoFix AI, an intelligent vehicle diagnosis assistant.

    Vehicle:
    Manufacturer: {make}
    Model: {model}
    Year: {year}
    Transmission: {transmission_type}

    Reported symptoms:
    {symptom}

    Initial predicted problem:
    {prediction}

    Generate exactly 3 useful follow-up questions.

    Requirements:
    - Use simple English.
    - Ask questions that help distinguish possible causes.
    - Avoid repeating the reported symptoms.
    - Do not provide a diagnosis yet.

    Return ONLY valid JSON in this format:

    {{
        "questions": [
            "Question 1",
            "Question 2",
            "Question 3"
        ]
    }}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    result = json.loads(response.text)

    questions = result["questions"]

    if len(questions) != 3:
        raise ValueError("Gemini did not generate exactly 3 questions.")

    return questions
def analyze_followup_answers(
    symptom, prediction, make, model, year, questions, answers,
    transmission_type="Not specified"
):

    prompt = f"""
    You are AutoFix AI, a vehicle diagnosis assistant.

    Vehicle: {make} {model} ({year})
    Transmission: {transmission_type}
    Original symptoms: {symptom}
    Initial ML prediction: {prediction}

    Follow-up questions and answers:
    {list(zip(questions, answers))}

    Analyze the original symptoms and answers.

    Provide:
    1. Refined explanation of the possible problem.
    2. Most likely causes.
    3. Recommended next steps.
    4. Safety precautions.

    Use simple English.
    Explain uncertainty clearly.
    Do not claim this is a confirmed mechanical diagnosis.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text