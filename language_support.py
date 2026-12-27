import os
from dotenv import load_dotenv
from google import genai
load_dotenv()
_client=None
def _get_client():
    global _client
    if _client is None:
        key=os.getenv("GEMINI_API_KEY")
        if not key: raise RuntimeError("GEMINI_API_KEY is not configured.")
        _client=genai.Client(api_key=key)
    return _client
def translate_symptom_to_english(text, language):
    if language!="si": return text
    prompt=f"Translate this Sinhala vehicle symptom faithfully into clear English. Do not diagnose or add facts. Return only the translation.\\n{text}"
    result=(_get_client().models.generate_content(model="gemini-3.5-flash-lite",contents=prompt).text or "").strip()
    if not result: raise ValueError("Sinhala symptom translation returned empty text.")
    return result
def translate_text(text, language):
    if language!="si" or not text:return text
    prompt=f"Translate this vehicle diagnosis content into natural Sri Lankan Sinhala. Preserve Markdown, numbers, measurements and technical meaning. Return only translation.\\n{text}"
    result=(_get_client().models.generate_content(model="gemini-3.5-flash-lite",contents=prompt).text or "").strip()
    return result or text
