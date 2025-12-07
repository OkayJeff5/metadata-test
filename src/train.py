import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleNN
from dataset import get_data_loaders
from utils import save_metrics
from generate_iot_data import generate_synthetic_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def train_and_evaluate():
    # Generate and split data
    X, y = generate_synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Get data loaders
    train_loader, test_loader = get_data_loaders(X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor)

    # Initialize model, loss, and optimizer
    model = SimpleNN(input_size=X_train.shape[1], num_classes=len(set(y)))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    for epoch in range(10):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        print(f'Epoch {epoch+1}, Loss: {loss.item()}')

    # Save metrics
    save_metrics({'final_loss': loss.item()})

if __name__ == "__main__":
    train_and_evaluate()
