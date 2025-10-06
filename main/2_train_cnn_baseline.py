import os
import glob
import random
import shutil
import xml.etree.ElementTree as ET
from ultralytics import YOLO

# --- 1. 라이브러리 설치 ---
!pip install ultralytics -q

# --- 2. 데이터 다운로드 및 압축 해제 ---
print("📥 데이터셋 다운로드를 시작합니다...")
if not os.path.exists('/content/images'):
    !wget -q https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz; tar -xf images.tar.gz
if not os.path.exists('/content/annotations'):
    !wget -q https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz; tar -xf annotations.tar.gz
print("✅ 데이터 다운로드 완료.")

# --- 3. YOLO 훈련용 데이터 준비 ---
print("\n📝 YOLO 훈련용 데이터를 준비합니다...")
images_folder_path = '/content/images'
annotations_folder_path = '/content/annotations'
labels_base_dir = '/content/labels'

# XML을 TXT로 변환
xml_dir = os.path.join(annotations_folder_path, 'xmls')
os.makedirs(labels_base_dir, exist_ok=True)
xml_files = glob.glob(os.path.join(xml_dir, '*.xml'))
for xml_file in xml_files:
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    if size is None: continue
    width, height = int(size.find('width').text), int(size.find('height').text)
    filename = root.find('filename').text
    label_path = os.path.join(labels_base_dir, os.path.splitext(filename)[0] + '.txt')
    with open(label_path, 'w') as f:
        for obj in root.iter('object'):
            bndbox = obj.find('bndbox')
            box = [int(bndbox.find(tag).text) for tag in ['xmin', 'ymin', 'xmax', 'ymax']]
            coords = ((box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height, (box[2] - box[0]) / width, (box[3] - box[1]) / height)
            f.write(f"0 {' '.join(map(str, coords))}\n")
print(f"✅ XML to TXT 변환 완료: {len(xml_files)}개 파일 생성")

# 데이터 분할
train_img_dir, val_img_dir = [os.path.join(images_folder_path, d) for d in ['train', 'val']]
train_lbl_dir, val_lbl_dir = [os.path.join(labels_base_dir, d) for d in ['train', 'val']]
for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]: os.makedirs(d, exist_ok=True)
valid_images = [f for f in glob.glob(os.path.join(images_folder_path, '*.*')) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
image_basenames = [os.path.splitext(os.path.basename(f))[0] for f in valid_images]
random.shuffle(image_basenames)
split_point = int(len(image_basenames) * 0.8)
train_names, val_names = (image_basenames[:split_point], image_basenames[split_point:])
def move_files_local(names, img_src, lbl_src, img_dest, lbl_dest):
    count = 0
    for name in names:
        img_path_list = glob.glob(os.path.join(img_src, name + '.*'))
        if not img_path_list: continue
        img_path, lbl_path = img_path_list[0], os.path.join(lbl_src, name + '.txt')
        if os.path.exists(img_path) and os.path.exists(lbl_path):
            shutil.move(img_path, os.path.join(img_dest, os.path.basename(img_path)))
            shutil.move(lbl_path, os.path.join(lbl_dest, os.path.basename(lbl_path)))
            count += 1
    return count
train_moved = move_files_local(train_names, images_folder_path, labels_base_dir, train_img_dir, train_lbl_dir)
val_moved = move_files_local(val_names, images_folder_path, labels_base_dir, val_img_dir, val_lbl_dir)
print(f"✅ 데이터 분할 완료: train {train_moved}개, val {val_moved}개")


# YAML 파일 생성
with open('dataset.yaml', 'w') as f: f.write("path: /content\ntrain: images/train\nval: images/val\nnames:\n  0: pet\n")
print("✅ YAML 파일 생성 완료.")

# --- 4. YOLOv8 모델 훈련 ---
print("\n\n🚀 YOLOv8 모델 훈련을 시작합니다...")
model = YOLO('yolov8n.pt')
results = model.train(
    data='dataset.yaml',
    epochs=15,
    imgsz=640,
    project='pet_detection_project'
)
print("🎉 훈련 최종 완료!")