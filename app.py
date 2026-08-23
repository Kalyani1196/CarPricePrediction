import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
import matplotlib.pyplot as plt
import seaborn as sns


df=pd.read_csv("data.csv")
# print(df.head())
# print(df.tail())
# print(df.shape)
# print(df.info())


def clean_col_names(df):
    cols=df.columns
    new_cols=[]
    for col in cols:
        new_col=col.lower().replace(' ','_').replace('-','_')
        new_cols.append(new_col)
    df.columns=new_cols
    return df

df=clean_col_names(df)

#Handle missing values
num_cols_to_impute=['engine_hp','engine_cylinders','number_of_doors']
for col in num_cols_to_impute:
    df[col]=df[col].fillna(df[col].median())
    
df['engine_fuel_type'] = df['engine_fuel_type'].fillna(df['engine_fuel_type'].mode()[0])

df['market_category'] = df['market_category'].fillna('Unknown')

df['engine_hp'] = df['engine_hp'].astype(int)
df['engine_cylinders'] = df['engine_cylinders'].astype(int)
df['number_of_doors'] = df['number_of_doors'].astype(int)

# print(df.info())


# 1️⃣ Drop 'model' column
df = df.drop('model', axis=1)

# 2️⃣ Handle 'market_category'
df['market_category'] = df['market_category'].fillna('Unknown')
df['market_category'] = df['market_category'].apply(lambda x: [cat.strip() for cat in x.split(',')])

# Use MultiLabelBinarizer to create 0/1 columns automatically
mlb = MultiLabelBinarizer()
market_cat_encoded = pd.DataFrame(mlb.fit_transform(df['market_category']),
                                  columns=[f"market_category_{c.lower().replace(' ', '_')}" for c in mlb.classes_])

# Join the new columns to the main df
df = pd.concat([df.drop('market_category', axis=1), market_cat_encoded], axis=1)

# 3️⃣ Transform 'msrp' → 'log_msrp'
df['log_msrp'] = np.log1p(df['msrp'])



print("Starting Data Visualization...")

# 4a. Scatter Plot: Engine HP vs. MSRP
plt.figure(figsize=(8, 6))
sns.scatterplot(x='engine_hp', y='msrp', data=df, alpha=0.6, color='darkblue')
plt.title('Relationship: Engine Horsepower vs. Car Price (MSRP)')
plt.xlabel('Engine HP (Horsepower)')
plt.ylabel('MSRP (US Dollars)')
plt.ticklabel_format(style='plain', axis='y', scilimits=(0,0)) 
plt.tight_layout()
plt.savefig('eda_hp_vs_msrp_plain.png')
plt.close()
print("   - eda_hp_vs_msrp_plain.png saved.")

# 4b. Median MSRP by Transmission Type (Bar Chart)
trans_order = df.groupby('transmission_type')['msrp'].median().sort_values(ascending=False).index
plt.figure(figsize=(8, 6))
sns.barplot(x='transmission_type', y='msrp', data=df, estimator=np.median, ci=None, order=trans_order, palette='Pastel1')
plt.title('Median Car Price (MSRP) by Transmission Type')
plt.xlabel('Transmission Type')
plt.ylabel('Median MSRP (US Dollars)')
plt.xticks(rotation=15, ha='right')
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.tight_layout()
plt.savefig('eda_median_msrp_by_transmission_plain.png')
plt.close()
print("   - eda_median_msrp_by_transmission_plain.png saved.")

# 4c. Median MSRP by Driven Wheels (Bar Chart)
driven_order = df.groupby('driven_wheels')['msrp'].median().sort_values(ascending=False).index
plt.figure(figsize=(8, 6))
sns.barplot(x='driven_wheels', y='msrp', data=df, estimator=np.median, ci=None, order=driven_order, palette='Set3')
plt.title('Median Car Price (MSRP) by Driven Wheels')
plt.xlabel('Driven Wheels')
plt.ylabel('Median MSRP (US Dollars)')
plt.xticks(rotation=15, ha='right')
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.tight_layout()
plt.savefig('eda_median_msrp_by_driven_wheels_plain.png')
plt.close()
print("   - eda_median_msrp_by_driven_wheels_plain.png saved.")

# 4d. Median MSRP by Engine Fuel Type (Bar Chart)
fuel_counts = df['engine_fuel_type'].value_counts()
fuel_types_to_keep = fuel_counts[fuel_counts > 100].index.tolist()
df_fuel_filtered = df[df['engine_fuel_type'].isin(fuel_types_to_keep)].copy()
fuel_order = df_fuel_filtered.groupby('engine_fuel_type')['msrp'].median().sort_values(ascending=False).index

plt.figure(figsize=(10, 6))
sns.barplot(x='engine_fuel_type', y='msrp', data=df_fuel_filtered, estimator=np.median, ci=None, order=fuel_order, palette='Set2')
plt.title('Median Car Price (MSRP) by Engine Fuel Type (Major Categories)')
plt.xlabel('Engine Fuel Type')
plt.ylabel('Median MSRP (US Dollars)')
plt.xticks(rotation=45, ha='right')
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.tight_layout()
plt.savefig('eda_median_msrp_by_fuel_type_plain.png')
plt.close()
print("   - eda_median_msrp_by_fuel_type_plain.png saved.")

print("Data Visualization Complete.")

# 5. NOW DROP MSRP before final encoding and saving
df = df.drop('msrp', axis=1)
# 4️⃣ Print result
print("✅ Columns after processing:")
print(df.head().to_string(index=False))
print("\n✅ Final shape:", df.shape)


# 4. One-Hot Encoding for remaining nominal categorical features
categorical_cols_to_encode = [
    'make', 'engine_fuel_type', 'transmission_type', 'driven_wheels',
    'vehicle_size', 'vehicle_style'
]

# Apply one-hot encoding
df_processed = pd.get_dummies(df, columns=categorical_cols_to_encode, drop_first=True)

# Save the final preprocessed dataframe
df_processed.to_csv('preprocessed_data.csv', index=False)

# Display the shape and a few columns of the final dataframe
print("Final processed dataframe shape:", df_processed.shape)
print("\nFirst 5 rows of the final processed dataframe (showing a subset of columns):")
print(df_processed.iloc[:, :10].head().to_string(index=False))