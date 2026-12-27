import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

# Create Gemini client
client = genai.Client(api_key=API_KEY)


def diagnose_vehicle(symptom, make, model, year):

    prompt = f"""
    You are AutoFix AI, a vehicle diagnosis assistant.

    Vehicle:
    Manufacturer: {make}
    Model: {model}
    Year: {year}

    Reported symptoms:
    {symptom}

    Please provide:

    1. Explanation of the reported symptoms.
    2. Possible causes.
    3. Recommended next steps.
    4. Important safety precautions.

    Be clear and use simple English.

    Do not claim to provide a confirmed mechanical diagnosis.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not getattr(response, "text", None):
        return "No diagnosis guidance could be generated. Please check the vehicle symptoms and try again."

    return response.text.strip()