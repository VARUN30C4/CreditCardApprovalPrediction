import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("static/charts", exist_ok=True)

df = pd.read_csv("dataset/application_record.csv")

# Gender Distribution
plt.figure(figsize=(6,4))
df["CODE_GENDER"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Gender Distribution")
plt.ylabel("")
plt.savefig("static/charts/gender.png")
plt.close()

# Income Distribution
plt.figure(figsize=(7,4))
plt.hist(df["AMT_INCOME_TOTAL"], bins=30)
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Applicants")
plt.savefig("static/charts/income.png")
plt.close()

# Education Distribution
plt.figure(figsize=(8,5))
df["NAME_EDUCATION_TYPE"].value_counts().plot(kind="bar")
plt.title("Education Distribution")
plt.xticks(rotation=25)
plt.savefig("static/charts/education.png")
plt.close()

# Occupation Distribution
plt.figure(figsize=(10,5))
df["OCCUPATION_TYPE"].fillna("Unknown").value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Occupations")
plt.xticks(rotation=35)
plt.savefig("static/charts/occupation.png")
plt.close()

print("Charts Generated Successfully!")