from cost_estimator import estimate_repair_cost

result = estimate_repair_cost(
    repair_type="Cooling System",
    make="Toyota",
    model="Corolla"
)

print("REPAIR COST ESTIMATION")
print("======================")

if result:
    print("Parts Cost:", result["parts_cost"])
    print("Labour Cost:", result["labor_cost"])
    print("Total Cost:", result["total_cost"])
    print("Currency: LKR")
else:
    print("No matching repair prices found.")