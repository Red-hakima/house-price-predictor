import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic housing data
n_samples = 1000

data = {
    'square_feet': np.random.randint(800, 4000, n_samples),
    'bedrooms': np.random.randint(1, 6, n_samples),
    'bathrooms': np.random.randint(1, 4, n_samples),
    'age_years': np.random.randint(0, 50, n_samples),
    'lot_size': np.random.randint(2000, 15000, n_samples),
    'garage_spaces': np.random.randint(0, 4, n_samples),
    'location_score': np.random.randint(1, 11, n_samples),  # 1-10 rating
}

# Create realistic price based on features with some noise
base_price = 50000
price = (
    base_price +
    data['square_feet'] * 150 +
    data['bedrooms'] * 15000 +
    data['bathrooms'] * 10000 -
    data['age_years'] * 2000 +
    data['lot_size'] * 5 +
    data['garage_spaces'] * 8000 +
    data['location_score'] * 25000 +
    np.random.normal(0, 30000, n_samples)  # Add noise
)

data['price'] = price

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('housing_data.csv', index=False)

print("✅ Generated housing_data.csv with", n_samples, "samples")
print("\nFirst 5 rows:")
print(df.head())
print("\nPrice statistics:")
print(df['price'].describe())
