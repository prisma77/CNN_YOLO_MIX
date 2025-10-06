# 🚀 객체 탐지 전처리를 통한 이미지 분류 성능 향상 연구

> **YOLOv8 기반 객체 탐지 → ResNet50 분류기 성능 향상 검증**

본 프로젝트는 기존 연구인 **“개와 고양이 이미지 구분과 탐지의 융합 알고리즘”**을 발전시켜,
**객체 탐지 모델(YOLOv8)을 전처리기로 활용**할 때 **CNN 분류기(ResNet50)의 성능 향상 여부**를 검증하는 것을 목표로 합니다.

---

## 📂 프로젝트 개요

* **핵심 아이디어:** 이미지에서 객체 영역을 정확히 추출하면 분류기의 학습이 개선될 수 있음
* **비교 실험:**

    * 🟢 **실험 A:** CNN 단독 학습 (Baseline)
    * 🔴 **실험 B:** YOLOv8 객체 탐지 모델 학습
    * 🔵 **실험 C:** YOLO 전처리 + CNN 융합 모델 학습

---

## 📦 데이터셋

* **Oxford-IIIT Pet Dataset**
* 스크립트 실행 시 **자동 다운로드 및 압축 해제**
* 개/고양이 37개 품종 이미지 + 주석(Annotations)

---

## ⚙️ 환경 설정

Python 가상환경을 생성 후 필수 라이브러리 설치:

```bash
pip install -r requirements.txt
```

**requirements.txt**

```text
torch
torchvision
ultralytics
opencv-python
scikit-learn
matplotlib
tqdm
pandas
seaborn
```

---

## 🔬 실험 재현 순서

아래 순서대로 스크립트를 실행하면 논문에 사용된 모든 실험을 재현할 수 있습니다.

### ✅ 1단계: 실험 B – YOLOv8 탐지 모델 학습

> 전처리용 객체 탐지 모델(`best.pt`)을 학습

```bash
python 1_train_yolo_detector.py
```

* 학습 완료 후 `runs/detect/train/weights/best.pt`에 저장
* 탐지 성능: **mAP50-95 ≈ 0.876**

---

### ✅ 2단계: 실험 A – CNN 단독 모델 학습 (Baseline)

> 원본 이미지로 ResNet50 학습 및 성능 평가

```bash
python 2_train_cnn_baseline.py
```

* 검증 정확도(Val Acc) ≈ **85%**

---

### ✅ 3단계: 실험 C – YOLO+CNN 융합 모델 학습

> YOLO로 잘라낸 객체 이미지를 입력으로 사용

```bash
python 3_train_cnn_fusion.py
```

* 검증 정확도(Val Acc) ≈ **91%**
* 과적합 감소 및 전반적인 성능 향상 확인

---

## 📊 실험 결과

> 아래 그래프는 `images/` 폴더에 저장된 결과를 인용

### 🟢 실험 A – CNN 단독 모델

![실험 A](images/실험%20A.png)

* 검증 정확도는 초기 급상승 후 **약 85% 수준**에서 안정화
* 훈련 정확도는 계속 상승 → **과적합(Overfitting) 경향** 발생
* 손실(Loss)은 전체적으로 감소 → 학습은 정상 진행

---

### 🔴 실험 B – YOLOv8 탐지 모델

![실험 B](images/실험%20B.png)

* **box_loss / cls_loss / dfl_loss** 모두 꾸준히 감소 → 안정적 학습
* Precision, Recall은 초기 급상승 → 높은 수준 유지
* 최종 **mAP50-95 ≈ 0.876** → 전처리에 활용 가능

---

### 🔵 실험 C – YOLO+CNN 융합 모델

![실험 C](images/실험%20C.png)

* 검증 정확도 **91%** 달성 → Baseline 대비 약 **+6% 향상**
* 훈련 정확도와 검증 정확도의 간격 축소 → **과적합 완화**
* Precision, Recall, F1-Score 모두 높은 점수로 안정적으로 수렴

---

## 📈 결론

| 모델                | Val Accuracy | Overfitting 경향 |
| ----------------- | -----------: | -------------- |
| CNN (Baseline)    |        ≈ 85% | 다소 높음          |
| YOLO+CNN (Fusion) |        ≈ 91% | 감소             |

* 객체 탐지를 통한 전처리는 CNN 분류기의 **일반화 성능 향상**에 효과적임
* 과적합 문제를 완화하며 신뢰도 높은 예측 성능을 달성

---

## 📁 프로젝트 구조

```
project/
├─ images/                   # README용 결과 그래프 (exp_A.png, exp_B.png, exp_C.png 권장)
├─ 1_train_yolo_detector.py  # 실험 B
├─ 2_train_cnn_baseline.py   # 실험 A
├─ 3_train_cnn_fusion.py     # 실험 C
├─ requirements.txt
└─ README.md
```

---
