# Phân đoạn u não với BraTS2020

Dự án nghiên cứu thị giác máy tính dùng MRI đa chuỗi để phân đoạn các vùng u não. Mục tiêu là hiểu dữ liệu và cách các quyết định về biểu diễn, tiền xử lý và đánh giá ảnh hưởng đến kết quả. Các notebook là báo cáo có thể đọc trên GitHub, gồm câu hỏi nghiên cứu, mã thực thi, hình, số liệu và diễn giải. [Hỗ trợ hiển thị notebook trên GitHub](https://docs.github.com/en/repositories/working-with-files/using-files/working-with-non-code-files#working-with-jupyter-notebook-files-on-github)

## Dữ liệu và mục tiêu phân đoạn

Audit metadata đã lưu ghi nhận 369 ca training có mặt nạ, gồm 1.845 thể tích, và 125 ca validation chính thức có 500 thể tích MRI. Cả hai báo cáo ghi 0 lỗi và 0 cảnh báo. Bộ nạp dùng NIfTI, trả MRI theo thứ tự `(C, X, Y, Z)` và mặt nạ theo `(X, Y, Z)`. [Mô tả dữ liệu và hình học](docs/dataset.md) · [Bản dữ liệu trên Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)

| Chuỗi | Thông tin tương phản |
| --- | --- |
| T1 | Giải phẫu trước tiêm chất tương phản |
| T1ce | Thành phần bắt thuốc sau tiêm |
| T2 | Các vùng giàu nước |
| FLAIR | Tăng tín hiệu quanh u khi tín hiệu dịch não tủy được khử |

Mặt nạ gốc có nhãn 0 cho nền, 1 cho phần lõi hoại tử hoặc u không bắt thuốc, 2 cho phù quanh u và 4 cho u bắt thuốc. Vùng đánh giá WT gồm {1, 2, 4}, TC gồm {1, 4} và ET gồm {4}. Các vùng này lồng nhau.

## Quy trình nghiên cứu

**Hiện có** → tìm và đọc dữ liệu NIfTI → audit metadata → trực quan hóa và khảo sát cường độ, nhãn và thể tích u.

**Các bước dự kiến** → tiền xử lý → thiết kế nạp dữ liệu cho mô hình → huấn luyện đường cơ sở → so sánh mô hình → đánh giá cuối.

| Notebook | Nội dung |
| --- | --- |
| [01 · Khảo sát dữ liệu](notebooks/01_dataset_exploration.ipynb) | MRI và mặt nạ, vùng WT/TC/ET, thống kê cường độ, mất cân bằng nhãn và so sánh giữa các ca |

Notebook hiện nhúng các hình từ lần khảo sát BraTS2020 trước và các bảng lập từ JSON đã lưu. Kiểm chứng chạy lại phiên bản báo cáo này trên BraTS2020 thật còn chờ Kaggle.

Các tên dự kiến tiếp theo là `02_data_preprocessing.ipynb`, `03_data_loading.ipynb`, `04_baseline_training.ipynb`, `05_model_comparison.ipynb` và `06_final_evaluation.ipynb`.

## Cấu trúc kho

```text
.
├── config.py, dataset.py, audit_dataset.py, visualization.py
├── data/
├── models/
├── docs/dataset.md
├── notebooks/01_dataset_exploration.ipynb
├── results/01_dataset_exploration/
│   ├── brats-training-metadata.json
│   ├── brats-validation-metadata.json
│   └── patient_statistics/
└── tests/
```

Các mô-đun Python cung cấp chức năng có thể dùng lại. Notebook giữ hình, bảng và diễn giải. Thư mục kết quả chứa [báo cáo audit và JSON theo bệnh nhân](results/01_dataset_exploration/). Dữ liệu MRI cục bộ đặt trong `data/`.

## Chạy cục bộ trên Windows

Dùng Python 3.11.9 và môi trường `.venv` từ thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe audit_dataset.py --help
```

Nếu có dữ liệu trong `data/brats2020`, chạy audit bằng `--root data/brats2020` và chọn tập bằng `--split training` hoặc `--split validation`. Chọn `--mode metadata` để đọc metadata hoặc `--mode full` để kiểm tra giá trị voxel. Khi mở notebook với dữ liệu cục bộ, đặt biến môi trường `BRATS2020_ROOT` thành đường dẫn tới dữ liệu.

## Chạy và lưu đầu ra trên Kaggle

Gắn bộ dữ liệu `awsaf49/brats20-dataset-training-validation`. Dùng bước đồng bộ và helper xác thực Git hiện có để chuẩn bị bản sao kho tại `/kaggle/working/CV-brain-tumor-segmentation`. Notebook đọc từ `/kaggle/input/datasets/awsaf49/brats20-dataset-training-validation`. Kaggle chỉ cho đọc ở `/kaggle/input` và xóa `/kaggle/working` khi môi trường hết hạn.

**Ô 1. Đồng bộ, cài công cụ chạy và ghi đầu ra vào chính notebook.** `nbconvert` dừng nếu một ô bị lỗi. Cờ `--inplace` lưu kết quả vào tệp trong kho. Chạy mã qua `%run` chỉ thực thi mã và không tự lưu đầu ra vào tệp notebook. [Tài liệu CLI của nbconvert](https://nbconvert.readthedocs.io/en/latest/usage.html#notebook-and-preprocessors)

```bash
%%bash
set -e
cd /kaggle/working/CV-brain-tumor-segmentation
git pull --ff-only origin main
python -m pip install -q -r requirements.txt 'nbconvert>=7,<8' ipykernel
python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=900 \
  notebooks/01_dataset_exploration.ipynb
```

**Ô 2. Kiểm tra notebook đã lưu và xem các tệp kết quả.** Mở notebook để duyệt trực quan hình, bảng và các thông báo được giữ lại.

```bash
%%bash
set -e
cd /kaggle/working/CV-brain-tumor-segmentation
python - <<'PY'
from pathlib import Path
import nbformat

path = Path("notebooks/01_dataset_exploration.ipynb")
notebook = nbformat.read(path, as_version=4)
nbformat.validate(notebook)
cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
outputs = [output for cell in cells for output in cell.outputs]
assert all(cell.execution_count is not None for cell in cells)
assert all(output.output_type != "error" for output in outputs)
images = sum("image/png" in output.get("data", {}) for output in outputs)
assert images > 0
print(f"{path.stat().st_size:,} bytes | {len(cells)} executed cells | {images} embedded PNGs")
directory = Path("results/01_dataset_exploration/patient_statistics")
for result in sorted(directory.glob("*_statistics.json")):
    print(f"{result.name}: {result.stat().st_size:,} bytes")
PY
git status --short
```

**Ô 3. Chỉ chạy sau khi duyệt kết quả.** Các đường dẫn dưới đây dành cho năm ca mặc định. Khi đổi danh sách ca, cập nhật các tệp JSON được stage. Lệnh push dùng helper xác thực Git đã cấu hình trong phiên Kaggle.

```bash
%%bash
set -e
cd /kaggle/working/CV-brain-tumor-segmentation
git add -- notebooks/01_dataset_exploration.ipynb \
  results/01_dataset_exploration/patient_statistics/BraTS20_Training_{001,089,128,355}_statistics.json \
  results/01_dataset_exploration/patient_statistics/BraTS20_Validation_001_statistics.json
git diff --cached --check
git diff --cached --stat
git commit -m "data: record BraTS2020 dataset exploration outputs"
git push origin main
```

Giữ hình, bảng và kết quả thực thi cần thiết từ thí nghiệm thật. Rà soát đầu ra trước khi commit để tránh nhật ký cài đặt, thông tin xác thực, mảng ảnh thô hoặc kết quả kiểm thử tổng hợp.
