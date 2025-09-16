import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('anxiety_data_unemployment.csv')

# Set seaborn style
sns.set(style="whitegrid")

# 1. Anxiety Level distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Anxiety_Level', data=df, order=['Low', 'Medium', 'High'], palette='viridis')
plt.title('Anxiety Level Distribution')
plt.xlabel('Anxiety Level')
plt.ylabel('Count')
plt.show()

# 2. Average Job Application Attempts by Anxiety Level
plt.figure(figsize=(8,5))
sns.barplot(x='Anxiety_Level', y='Job_Application_Attempts', data=df, order=['Low', 'Medium', 'High'], palette='magma')
plt.title('Average Job Application Attempts by Anxiety Level')
plt.xlabel('Anxiety Level')
plt.ylabel('Avg. Job Application Attempts')
plt.show()

# 3. Correlation heatmap of features
plt.figure(figsize=(12,10))
corr = df.drop(['Anxiety_Level'], axis=1).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()

# 4. Boxplot of Social Media Time Increase Percent by Anxiety Level
plt.figure(figsize=(8,5))
sns.boxplot(x='Anxiety_Level', y='Social_Media_Time_Increase_Percent', data=df, order=['Low', 'Medium', 'High'], palette='Set2')
plt.title('Social Media Time Increase % by Anxiety Level')
plt.xlabel('Anxiety Level')
plt.ylabel('Social Media Time Increase (%)')
plt.show()
