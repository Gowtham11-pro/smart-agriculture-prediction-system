import joblib

# Load the model bundle
bundle = joblib.load("agri_model.pkl")
encoders = bundle['encoders']

print("=== Allowed Commodities ===")
print(list(encoders['commodity'].classes_))

print("\n=== Allowed Varieties (Top 10) ===")
print(list(encoders['variety'].classes_)[:10])

print("\n=== Allowed Grades ===")
print(list(encoders['grade'].classes_))