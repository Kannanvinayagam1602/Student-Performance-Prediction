
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/02_student_performance.csv")

# Set graph style
sns.set_style("whitegrid")

# 1. Attendance Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["attendance_pct"], bins=20, kde=True)
plt.title("Attendance Percentage Distribution")
plt.xlabel("Attendance (%)")
plt.ylabel("Number of Students")
plt.show()

# 2. Study Hours Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["study_hours_week"], bins=20, kde=True)
plt.title("Weekly Study Hours Distribution")
plt.xlabel("Study Hours")
plt.ylabel("Number of Students")
plt.show()

# 3. Internal Marks Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["internal_marks_pct"], bins=20, kde=True)
plt.title("Internal Marks Distribution")
plt.xlabel("Internal Marks (%)")
plt.ylabel("Number of Students")
plt.show()

# 4. Final Score Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["final_score"], bins=20, kde=True)
plt.title("Final Score Distribution")
plt.xlabel("Final Score")
plt.ylabel("Number of Students")
plt.show()

# 5. Support Category Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="needs_support")
plt.title("Student Support Category")
plt.xlabel("Needs Support (0 = No, 1 = Yes)")
plt.ylabel("Number of Students")
plt.show()

# 6. Correlation Heatmap
plt.figure(figsize=(10, 7))
correlation = df.select_dtypes(include="number").drop(
    columns=["student_record_id"], errors="ignore"
).corr()

sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Student Performance Correlation Heatmap")
plt.show()

# 7. Boxplots
features = [
    "attendance_pct",
    "study_hours_week",
    "internal_marks_pct",
    "assignment_completion_pct",
    "previous_grade_pct",
    "final_score"
]

for feature in features:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df[feature])
    plt.title(feature + " - Outlier Analysis")
    plt.show()

print("EDA COMPLETED SUCCESSFULLY!")
