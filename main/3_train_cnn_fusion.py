import os
import glob
import shutil
import torch
import torchvision.models as models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score
from collections import defaultdict
import random
from ultralytics import YOLO
import cv2

# --- 1단계: 핵심 라이브러리 설치 및 임포트 ---
print("🔥 1/5: 핵심 라이브러리를 설치합니다...")
!pip install ultralytics scikit-learn opencv-python --upgrade -q
print("✅ 라이브러리 준비 완료.")

# --- 2단계: 데이터 다운로드 및 CNN용 구조화 ---
print("\n🔥 2/5: 데이터셋을 다운로드하고 CNN 훈련용으로 구조화합니다...")
if not os.path.exists('/content/images'):
    !wget -q https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz; tar -xf images.tar.gz
if not os.path.exists('/content/annotations'):
    !wget -q https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz; tar -xf annotations.tar.gz

cnn_dataset_path = '/content/classification_dataset'
train_path, val_path = [os.path.join(cnn_dataset_path, d) for d in ['train', 'val']]
if os.path.exists(cnn_dataset_path): shutil.rmtree(cnn_dataset_path)
os.makedirs(train_path, exist_ok=True); os.makedirs(val_path, exist_ok=True)
images_by_breed = defaultdict(list)
for img_file in glob.glob('/content/images/*.jpg'):
    breed_name = '_'.join(os.path.basename(img_file).split('_')[:-1])
    images_by_breed[breed_name].append(img_file)
for breed, files in images_by_breed.items():
    random.shuffle(files); split_point = int(len(files) * 0.8)
    train_files, val_files = files[:split_point], files[split_point:]
    os.makedirs(os.path.join(train_path, breed), exist_ok=True)
    for f in train_files: shutil.copy(f, os.path.join(train_path, breed))
    os.makedirs(os.path.join(val_path, breed), exist_ok=True)
    for f in val_files: shutil.copy(f, os.path.join(val_path, breed))
print("✅ CNN용 원본 데이터 준비 완료.")

# --- 3단계: 이미지 잘라내기 (`cropped_dataset` 생성) ---
print("\n🔥 3/5: 기존 `best.pt`로 이미지를 잘라냅니다...")
yolo_model_path = '/content/pet_detection_project/train/weights/best.pt'
cropped_dataset_path = '/content/cropped_dataset'

try:
    yolo_model = YOLO(yolo_model_path)
    print("✅ YOLOv8 모델을 성공적으로 불러왔습니다.")

    if os.path.exists(cropped_dataset_path): shutil.rmtree(cropped_dataset_path)
    os.makedirs(cropped_dataset_path, exist_ok=True)

    for split in ['train', 'val']:
        source_split_path, target_split_path = [os.path.join(p, split) for p in [cnn_dataset_path, cropped_dataset_path]]
        os.makedirs(target_split_path, exist_ok=True)
        for breed_folder in tqdm(os.listdir(source_split_path), desc=f"'{split}' 폴더 처리 중"):
            source_breed_path, target_breed_path = [os.path.join(p, breed_folder) for p in [source_split_path, target_split_path]]
            os.makedirs(target_breed_path, exist_ok=True)
            for img_name in os.listdir(source_breed_path):
                img_path = os.path.join(source_breed_path, img_name)
                results = yolo_model.predict(img_path, verbose=False); img = cv2.imread(img_path)
                if img is None: continue
                if results[0].boxes:
                    box = results[0].boxes[0].xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(img.shape[1], box[2]), min(img.shape[0], box[3])
                    if x1 < x2 and y1 < y2:
                        cv2.imwrite(os.path.join(target_breed_path, img_name), img[y1:y2, x1:x2])
                else:
                    shutil.copy(img_path, os.path.join(target_breed_path, img_name))
    print("✅ 이미지 잘라내기 완료. `cropped_dataset` 생성됨.")
except Exception as e:
    print(f"❌ 오류 발생: {e}. `best.pt` 파일 경로를 확인하거나, YOLO 훈련을 먼저 다시 실행해야 할 수 있습니다.")


# --- 4단계: '실험 C' 훈련 (잘라낸 이미지 사용) ---
print("\n🔥 4/5: '실험 C' - ResNet50 모델을 '잘라낸 이미지'로 훈련합니다...")
device, BATCH_SIZE, NUM_CLASSES, EPOCHS = ("cuda", 32, 37, 50)
train_transform = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
val_transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
train_dataset = datasets.ImageFolder(os.path.join(cropped_dataset_path, 'train'), transform=train_transform)
val_dataset = datasets.ImageFolder(os.path.join(cropped_dataset_path, 'val'), transform=val_transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
num_ftrs = model.fc.in_features; model.fc = torch.nn.Linear(num_ftrs, NUM_CLASSES)
model.to(device)
criterion, optimizer = torch.nn.CrossEntropyLoss(), torch.optim.AdamW(model.parameters(), lr=0.001)
history = {'train_loss': [],'val_loss': [],'train_acc': [],'val_acc': [],'val_precision': [],'val_recall': [],'val_f1': []}

for epoch in range(EPOCHS):
    # Training Loop
    model.train(); train_correct, train_total, current_train_loss = 0, 0, 0.0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Training]"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(); outputs = model(images); loss = criterion(outputs, labels)
        loss.backward(); optimizer.step()
        current_train_loss += loss.item(); _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0); train_correct += (predicted == labels).sum().item()
    avg_train_loss, train_accuracy = current_train_loss/len(train_loader), 100*train_correct/train_total

    # Validation Loop
    model.eval(); val_correct, val_total, current_val_loss = 0, 0, 0.0
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Validation]"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images); loss = criterion(outputs, labels)
            current_val_loss += loss.item(); _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0); val_correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().numpy()); all_preds.extend(predicted.cpu().numpy())
    avg_val_loss, val_accuracy = current_val_loss/len(val_loader), 100*val_correct/val_total
    precision, recall, f1 = (precision_score(all_labels, all_preds, average='macro', zero_division=0), recall_score(all_labels, all_preds, average='macro', zero_division=0), f1_score(all_labels, all_preds, average='macro', zero_division=0))
    print(f"Epoch {epoch+1}/{EPOCHS}, Val Acc: {val_accuracy:.2f}%")
    history['train_loss'].append(avg_train_loss); history['val_loss'].append(avg_val_loss)
    history['train_acc'].append(train_accuracy); history['val_acc'].append(val_accuracy)
    history['val_precision'].append(precision); history['val_recall'].append(recall); history['val_f1'].append(f1)

print(f"\n🎉 '실험 C' 완료! 최종 검증 정확도: {val_accuracy:.2f}%")

# --- 5단계: 훈련 결과 그래프 생성 및 저장 ---
print("\n🔥 5/5: 훈련 결과 그래프를 생성하고 저장합니다...")
plt.style.use('seaborn-v0_8-whitegrid')
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('Experiment C: YOLO+CNN Fusion (ResNet50) - Training Analysis', fontsize=16)
ax1.plot(history['train_loss'], label='Training Loss'); ax1.plot(history['val_loss'], label='Validation Loss'); ax1.set_title('Loss vs. Epochs'); ax1.set_xlabel('Epochs'); ax1.set_ylabel('Loss'); ax1.legend()
ax2.plot(history['train_acc'], label='Training Accuracy'); ax2.plot(history['val_acc'], label='Validation Accuracy'); ax2.set_title('Accuracy vs. Epochs'); ax2.set_xlabel('Epochs'); ax2.set_ylabel('Accuracy (%)'); ax2.legend()
ax3.plot(history['val_precision'], label='Validation Precision', color='c'); ax3.plot(history['val_recall'], label='Validation Recall', color='m'); ax3.set_title('Precision & Recall vs. Epochs'); ax3.set_xlabel('Epochs'); ax3.set_ylabel('Score'); ax3.legend()
ax4.plot(history['val_f1'], label='Validation F1-Score', color='y'); ax4.set_title('F1-Score vs. Epochs'); ax4.set_xlabel('Epochs'); ax4.set_ylabel('Score'); ax4.legend()
plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.savefig('experiment_C_ResNet50_results.png'); plt.show()
print("✅ 그래프를 'experiment_C_ResNet50_results.png' 파일로 저장했습니다.")