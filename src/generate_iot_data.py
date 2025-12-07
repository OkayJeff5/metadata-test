import numpy as np
import pandas as pd
import os

def generate_synthetic_iot_data(num_samples=1000):
    # Generate random data for temperature, humidity, and vibration
    temperature = np.random.normal(loc=25, scale=5, size=num_samples)
    humidity = np.random.normal(loc=50, scale=10, size=num_samples)
    vibration = np.random.normal(loc=0.5, scale=0.1, size=num_samples)

    # Define anomaly conditions
    is_anomaly = (temperature > 30) | (humidity < 40) | (vibration > 0.7)

    # Create a DataFrame
    data = pd.DataFrame({
        'temperature': temperature,
        'humidity': humidity,
        'vibration': vibration,
        'is_anomaly': is_anomaly.astype(int)
    })

    return data

def save_data_to_csv(data, filename='data/iot_readings.csv'):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    data.to_csv(filename, index=False)
    print(f"Data saved to {filename}")

if __name__ == '__main__':
    data = generate_synthetic_iot_data()
    save_data_to_csv(data)
