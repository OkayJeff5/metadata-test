import torch
import torch.nn as nn
import torch.optim as optim
import random
import argparse
from src.dataset import create_dataloaders
from src.utils import save_metrics_to_json
from src.model import IoTClassifier

def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs).squeeze()
        loss = criterion(outputs, labels.float())
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predicted = (outputs > 0.5).int()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    accuracy = 100 * correct / total
    return running_loss / len(train_loader), accuracy

def evaluate(model, test_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels.float())

            running_loss += loss.item()
            predicted = (outputs > 0.5).int()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    return running_loss / len(test_loader), accuracy

def main():
    parser = argparse.ArgumentParser(description='Train IoT Classifier')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='Ratio of training data')
    args = parser.parse_args()
    random_seed = 42
    torch.manual_seed(random_seed)
    random.seed(random_seed)

    train_loader, test_loader = create_dataloaders(batch_size=args.batch_size, train_ratio=args.train_ratio)
    model = IoTClassifier(input_dim=3)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    num_epochs = args.epochs
    metrics = {
        'train_loss': [],
        'train_accuracy': [],
        'random_seed': random_seed
    }

    for epoch in range(num_epochs):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer)
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%')
        metrics['train_loss'].append(train_loss)
        metrics['train_accuracy'].append(train_accuracy)
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer)
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%')

    test_loss, test_accuracy = evaluate(model, test_loader, criterion)
    print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')
    metrics['test_loss'] = test_loss
    metrics['test_accuracy'] = test_accuracy

    # Save metrics to JSON
    save_metrics_to_json(metrics, 'results/metrics.json')

if __name__ == "__main__":
    main()
