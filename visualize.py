import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from model import FashionCNN

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
test_dataset = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

model = FashionCNN()
model.load_state_dict(torch.load("fashion_cnn.pth")) 
model.eval()

class_names = ['Футболка', 'Штаны', 'Свитер', 'Платье', 'Пальто', 
               'Сандалии', 'Рубашка', 'Кроссовки', 'Сумка', 'Ботинки']

misclassified_images = []
misclassified_labels = []
misclassified_preds = []

#Поиск ошибок
with torch.no_grad():
    for data, target in test_loader:
        output = model(data)
        _, predicted = torch.max(output.data, 1)
        
        for i in range(len(target)):
            if predicted[i] != target[i] and len(misclassified_images) < 8:
                misclassified_images.append(data[i])
                misclassified_labels.append(target[i].item())
                misclassified_preds.append(predicted[i].item())

#График Loss
losses = [0.5260, 0.3614, 0.3196]
plt.figure(figsize=(8, 4))
plt.plot(range(1, 4), losses, marker='o', color='red')
plt.title('График Loss')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.grid(True)
plt.savefig('loss_graph.png')
print("График loss_graph.png сохранен")

#Визуализация ошибок
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
axes = axes.flatten()
for i in range(8):
    img = misclassified_images[i].squeeze() * 0.5 + 0.5 
    axes[i].imshow(img, cmap='gray')
    axes[i].set_title(f"Правда: {class_names[misclassified_labels[i]]}\nСеть: {class_names[misclassified_preds[i]]}", color='red', fontsize=10)
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('error_analysis.png')
print("Анализ ошибок error_analysis.png сохранен!")
