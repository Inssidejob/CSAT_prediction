import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization

# Environment Fixes
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ==========================================
# 1. DATA LOADING & CLEANING
# ==========================================
df = pd.read_csv('eCommerce_Customer_support_data.csv')

# Drop irrelevant columns
cols_to_drop = ['Unique id', 'Order_id', 'Agent_name', 'Customer Remarks']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# Convert Dates and Create 'Resolution Time'
df['Issue_reported at'] = pd.to_datetime(df['Issue_reported at'], errors='coerce')
df['issue_responded'] = pd.to_datetime(df['issue_responded'], errors='coerce')
df['Survey_response_Date'] = pd.to_datetime(df['Survey_response_Date'], errors='coerce')

df['Resolution_Time_Min'] = (df['issue_responded'] - df['Issue_reported at']).dt.total_seconds() / 60
df['Resolution_Time_Min'] = df['Resolution_Time_Min'].fillna(df['Resolution_Time_Min'].median())

# Handle Missing Values & Create Indicators
df['Price_Known'] = df['Item_price'].notnull().astype(int)
df['Item_price'] = df['Item_price'].fillna(0)
df['connected_handling_time'] = df['connected_handling_time'].fillna(0)
df.dropna(subset=['CSAT Score'], inplace=True)

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (15 CHARTS)
# ==========================================

# --- Univariate Analysis ---

# Chart 1: Distribution of CSAT Scores
plt.figure(figsize=(8, 5))
sns.countplot(x='CSAT Score', data=df, palette='viridis')
plt.title('1. Distribution of CSAT Scores')
plt.show()

# Chart 2: Proportion of Communication Channels
plt.figure(figsize=(6, 6))
df['channel_name'].value_counts().plot.pie(autopct='%1.1f%%', cmap='Set2')
plt.title('2. Proportion of Communication Channels')
plt.ylabel('')
plt.show()

# Chart 3: Top 10 Issue Categories
plt.figure(figsize=(10, 6))
sns.countplot(y='category', data=df, order=df['category'].value_counts().iloc[:10].index, palette='mako')
plt.title('3. Top 10 Customer Issue Categories')
plt.show()

# Chart 4: Agent Shift Distribution
plt.figure(figsize=(8, 5))
sns.countplot(x='Agent Shift', data=df, palette='pastel', order=df['Agent Shift'].value_counts().index)
plt.title('4. Ticket Volume by Agent Shift')
plt.show()

# Chart 5: Resolution Time Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df['Resolution_Time_Min'], bins=50, kde=True, color='purple')
plt.xlim(0, df['Resolution_Time_Min'].quantile(0.95))
plt.title('5. Distribution of Resolution Time (Minutes)')
plt.show()

# --- Bivariate Analysis ---

# Chart 6: CSAT by Channel
plt.figure(figsize=(8, 5))
sns.countplot(x='CSAT Score', hue='channel_name', data=df, palette='Set1')
plt.title('6. CSAT Scores across Communication Channels')
plt.show()

# Chart 7: Resolution Time vs CSAT
plt.figure(figsize=(10, 6))
sns.boxplot(x='CSAT Score', y='Resolution_Time_Min', data=df, palette='coolwarm')
plt.ylim(0, df['Resolution_Time_Min'].quantile(0.90))
plt.title('7. Resolution Time by CSAT Score')
plt.show()

# Chart 8: Agent Tenure vs CSAT
plt.figure(figsize=(10, 6))
sns.countplot(x='Tenure Bucket', hue='CSAT Score', data=df, palette='Spectral')
plt.title('8. CSAT Score Breakdown by Agent Tenure')
plt.show()

# Chart 9: Average Item Price per Category
plt.figure(figsize=(10, 6))
avg_price_cat = df.groupby('category')['Item_price'].mean().sort_values(ascending=False).head(10)
sns.barplot(x=avg_price_cat.values, y=avg_price_cat.index, palette='magma')
plt.title('9. Average Item Price of Top 10 Issue Categories')
plt.show()

# Chart 10: Connected Handling Time vs CSAT
plt.figure(figsize=(10, 6))
sns.violinplot(x='CSAT Score', y='connected_handling_time', data=df, palette='muted')
plt.ylim(0, df['connected_handling_time'].quantile(0.95))
plt.title('10. Connected Handling Time vs CSAT Score')
plt.show()

# Chart 11: CSAT Over Time
daily_csat = df.groupby(df['Survey_response_Date'].dt.date)['CSAT Score'].mean()
plt.figure(figsize=(12, 5))
plt.plot(daily_csat.index, daily_csat.values, marker='o', color='teal')
plt.title('11. Average Daily CSAT Score')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()

# Chart 12: Price Known vs CSAT
plt.figure(figsize=(8, 5))
sns.countplot(x='CSAT Score', hue='Price_Known', data=df, palette='dark')
plt.title('12. CSAT Scores: Known vs Unknown Item Prices')
plt.show()

# --- Multivariate Analysis ---

# Chart 13: Resolution vs Handling Time colored by CSAT
plt.figure(figsize=(10, 6))
sample_df = df.sample(n=min(5000, len(df)), random_state=42)
sns.scatterplot(x='Resolution_Time_Min', y='connected_handling_time', hue='CSAT Score', palette='coolwarm', data=sample_df, alpha=0.6)
plt.xlim(0, sample_df['Resolution_Time_Min'].quantile(0.95))
plt.ylim(0, sample_df['connected_handling_time'].quantile(0.95))
plt.title('13. Resolution Time vs Handling Time (Colored by CSAT)')
plt.show()

# Chart 14: Correlation Heatmap
plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=['float64', 'int64', 'int32']).columns
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdYlGn', fmt=".2f", linewidths=0.5)
plt.title('14. Correlation Heatmap of Numerical Features')
plt.show()

# Chart 15: Pairplot
features_to_plot = ['Resolution_Time_Min', 'Item_price', 'connected_handling_time', 'CSAT Score']
sample_df_pair = df.sample(n=min(2000, len(df)), random_state=42)
sns.pairplot(sample_df_pair[features_to_plot], hue='CSAT Score', palette='viridis', corner=True)
plt.suptitle('15. Pairplot of Key Numerical Features', y=1.02)
plt.show()

# ==========================================
# 3. FEATURE ENGINEERING & PREPARATION
# ==========================================
cat_cols = ['channel_name', 'category', 'Sub-category', 'Tenure Bucket', 'Agent Shift']
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

X = df[['channel_name', 'category', 'Sub-category', 'Tenure Bucket', 'Agent Shift', 'Item_price', 'Resolution_Time_Min', 'Price_Known', 'connected_handling_time']]
y = df['CSAT Score'] - 1  # Convert 1-5 to 0-4

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# 4. ML MODEL IMPLEMENTATION (ANN)
# ==========================================
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.2),
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dense(16, activation='relu'),
    Dense(5, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=1)

# ==========================================
# 5. EVALUATION, SAVING & SANITY CHECK
# ==========================================
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nFinal Model Accuracy: {accuracy*100:.2f}%")

model.save('CSAT_Model.h5')

loaded_model = load_model('CSAT_Model.h5')
test_samples = X_test[:3]
predictions = loaded_model.predict(test_samples)
predicted_classes = np.argmax(predictions, axis=1) + 1

print(f"Predicted CSAT Scores (Sanity Check): {predicted_classes}")
print(f"Actual CSAT Scores (Sanity Check):    {y_test.iloc[:3].values + 1}")