print("EDA PROGRAM STARTED!")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/02_student_performance.csv")

print("Dataset loaded successfully!")
print(df.head())

plt.figure(figsize=(8, 5))
sns.histplot(df["final_score"], kde=True)

plt.title("Final Score Distribution")
plt.xlabel("Final Score")

plt.show()

print("EDA COMPLETED!")