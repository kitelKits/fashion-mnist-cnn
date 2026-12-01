import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import FashionCNN

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_dataset = datasets.FashionMNIST(root = './data', train = True, download = True, transform = transform)
test_dataset = datasets.FashionMNIST(root = './data', train = False, download = True, transform = transform)

train_loader = DataLoader(train_dataset, batch_size = 64, shuffle = True)
test_loader = DataLoader(test_dataset, batch_size = 64, shuffle = False)

#Создание модели

model = FashionCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

#Обучение модели 

epochs = 3
for epoch in range(epochs):
  model.train()
  running_loss = 0.0

  for batch_idx, (data, target) in enumerate(train_loader):
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    loss.backward()
    optimizer.step()
    running_loss += loss.item()

    if batch_idx % 300 == 0:
      print(f"Эпоха {epoch+1}, Батч {batch_idx}, Loss: {loss.item():.4f}")
    
  print(f"--- Эпоха {epoch+1} завершена, Средний Loss: {running_loss / len(train_loader):.4f} ---")

#Тестирование

model.eval()
correct = 0
total = 0

with torch.no_grad():
  for data, target in test_loader:
    output = model(data)
    _, predicted = torch.max(output.data, 1)
    total += target.size(0)
    correct += (predicted == target).sum().item()

accuracy = 100 * correct / total
print(f"Точность модели на тестовых данных: {accuracy:.2f}")

torch.save(model.state_dict(), "fashion_cnn.pth")
print("Модель сохранена в файл fashion_cnn.pth")
