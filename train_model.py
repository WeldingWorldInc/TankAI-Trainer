# Step 1: Import all the tools we need
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import os

print("--- Starting AI Model Training (Final Version - Training Only) ---")

# Step 2: Load your data from the CSV file
try:
    dataset = pd.read_csv('tank_data.csv')
    print("Successfully loaded tank_data.csv")
except FileNotFoundError:
    print("Error: 'tank_data.csv' not found. Please make sure it's in the same folder as this script.")
    exit()

# Step 3: Prepare the data
features = dataset[['length', 'width', 'height', 'thickness']]
labels = dataset['price']

scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)
print("Data has been prepared and scaled.")

# Step 4: Define the "Brain" of our AI (the Neural Network Model)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(units=32, activation='relu', input_shape=[4]),
    tf.keras.layers.Dense(units=32, activation='relu'),
    tf.keras.layers.Dense(units=16, activation='relu'),
    tf.keras.layers.Dense(units=1)
])

# Step 5: Compile the model
model.compile(optimizer='adam', loss='mean_absolute_error')
print("AI Model has been defined and compiled.")
model.summary()

# Step 6: Train the model
print("\n--- Starting Training ---")
history = model.fit(features_scaled, labels, epochs=500, verbose=1)
print("--- Training Finished ---")

# Step 7: Save the trained model in the standard Keras format
# This will create a single file named 'tank_price_model.keras'
model.save('tank_price_model.keras')

print(f"\n--- AI Model Saved! ---")
print("Your trained model has been saved as 'tank_price_model.keras'.")
print("\nNEXT STEP: Run the converter command in your terminal.")

