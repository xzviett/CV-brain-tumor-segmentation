# Phân đoạn u não với BraTS2020

Dự án học tập và nghiên cứu độc lập về xử lý ảnh MRI, thuật toán phân đoạn và phương pháp thực nghiệm. Phần dữ liệu cung cấp cách tìm bệnh nhân, đọc ảnh NIfTI và kiểm tra tính toàn vẹn cho các hướng tiếp cận 2D, 2.5D và 3D.

## Cấu trúc kho

```text
.
├── data/
├── models/
├── notebooks/
│   └── dataset_exploration.ipynb
├── results/
├── docs/
│   └── dataset.md
├── tests/
├── dataset.py
├── audit_dataset.py
├── config.py
├── visualization.py
├── requirements.txt
├── README.md
├── AGENTS.md
└── .gitignore
```

`dataset.py` tìm bệnh nhân và nạp ảnh NIfTI. `config.py` chứa cấu trúc và hình học kỳ vọng của BraTS2020. `audit_dataset.py` kiểm tra dữ liệu và ghi báo cáo. Đặt dữ liệu cục bộ trong `data/` và báo cáo tạm trong `results/audits/`. Có thể theo dõi kết quả nghiên cứu nhẹ trong `results/`.

## Windows

Từ thư mục gốc của kho, dùng môi trường `.venv` hiện có với Python 3.11.9.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe audit_dataset.py --help
```

Chọn thư mục chứa hai nhánh `BraTS2020_TrainingData` và `BraTS2020_ValidationData`. Ví dụ sau giả định dữ liệu nằm ở `data/brats2020`.

```powershell
.\.venv\Scripts\python.exe audit_dataset.py --root data/brats2020 --split training --mode metadata --report results/audits/training-metadata.json
```

Đổi `--mode` thành `full` để đọc giá trị voxel và đổi `--split` thành `validation` để kiểm tra tập validation chính thức. Khi cần đổi cấu trúc thư mục hoặc số bệnh nhân kỳ vọng, dùng `--config` với một tệp Python đáng tin cậy khai báo `CONFIG` kiểu `DatasetConfig`. Có thể tạo cấu hình đó từ `config.BRATS2020` bằng `dataclasses.replace`. Báo cáo JSON được ghi bên ngoài thư mục dữ liệu.

## Kaggle

Gắn dữ liệu vào notebook rồi chạy từng ô sau từ thư mục gốc của bản sao kho đã đồng bộ. Báo cáo được ghi vào `/kaggle/working`. [Bộ dữ liệu BraTS2020 trên Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)

```python
%pip install -r requirements.txt
```

```python
!python audit_dataset.py --root /kaggle/input/datasets/awsaf49/brats20-dataset-training-validation --split training --mode metadata --report /kaggle/working/brats-training-metadata.json
```

```python
!python audit_dataset.py --root /kaggle/input/datasets/awsaf49/brats20-dataset-training-validation --split validation --mode metadata --report /kaggle/working/brats-validation-metadata.json
```

```python
!python audit_dataset.py --root /kaggle/input/datasets/awsaf49/brats20-dataset-training-validation --split training --mode full --report /kaggle/working/brats-training-full.json
```

```python
!python audit_dataset.py --root /kaggle/input/datasets/awsaf49/brats20-dataset-training-validation --split validation --mode full --report /kaggle/working/brats-validation-full.json
```

## Nạp dữ liệu từ Python

```python
from pathlib import Path

from config import BRATS2020
from dataset import discover_patients, load_patient

patients = discover_patients(Path("data/brats2020"), BRATS2020, "training")
patient = load_patient(patients[0], BRATS2020)
```

`patient.mri` có dạng `(C, X, Y, Z)`. `patient.segmentation` có dạng `(X, Y, Z)` khi có nhãn. Xem [tài liệu dữ liệu](docs/dataset.md) để hiểu ý nghĩa hình học, nhãn và cách đọc báo cáo.

## Khảo sát ảnh MRI

Mở [notebook khảo sát dữ liệu](notebooks/dataset_exploration.ipynb) để xem các mặt phẳng giải phẫu, lớp phủ mặt nạ và phân bố cường độ theo bệnh nhân. Đặt `REPO_ROOT` và `DATASET_ROOT` theo vị trí kho và dữ liệu trên Kaggle. Hình PNG và thống kê JSON được xuất vào `results/raw_dataset_visualization/`.
