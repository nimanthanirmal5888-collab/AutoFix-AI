from ai_agent import diagnose_vehicle

response = diagnose_vehicle(
    symptom="Engine suddenly shuts off while driving",
    make="Toyota",
    model="Corolla",
    year="2018"
)

print("\nAUTOFIX AI RESPONSE")
print("===================")
print(response)