
import pandas as pd
import numpy as np

df = pd.read_csv("dataset/02_student_performance.csv")

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== LAST 5 RECORDS ==========")
print(df.tail())

print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())


print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== SUPPORT CATEGORY ==========")
print(df["needs_support"].value_counts())

print("\n========== SUPPORT PERCENTAGE ==========")
print(df["needs_support"].value_counts(normalize=True) * 100)

print("\n========== INSPECTION COMPLETED ==========")
