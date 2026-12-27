from interactive_diagnosis import generate_followup_questions

questions = generate_followup_questions(
    symptom="My car produces dark smoke from the exhaust",
    prediction="Engine",
    make="Toyota",
    model="Carina",
    year="2018"
)

print("\nAUTO FIX AI - FOLLOW-UP QUESTIONS")
print("==================================")

for number, question in enumerate(questions, start=1):
    print(f"{number}. {question}")