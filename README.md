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

Quy trình đi từ NIfTI qua khảo sát, tiền xử lý và cache theo split đến huấn luyện U-Net 2D và đánh giá trên thể tích gốc.

| Notebook | Nội dung |
| --- | --- |
| [01 · Khảo sát dữ liệu](notebooks/01_dataset_exploration.ipynb) | MRI và mặt nạ, vùng WT/TC/ET, thống kê cường độ, mất cân bằng nhãn và so sánh giữa các ca |
| [02 · Tiền xử lý dữ liệu](notebooks/02_data_preprocessing.ipynb) | Chia tập, cắt động, Z-score theo chuỗi, kiểm tra phục hồi và thống kê tập training |
| [02a · Phân tích lỗi cắt MRI](notebooks/02a_preprocessing_failure_analysis.ipynb) | Tọa độ voxel u ngoài hộp cắt, lớp phủ ba mặt phẳng, liên thông và độ nhạy theo lề ở ca training 091 và 344 |
| [03 · Nạp dữ liệu](notebooks/03_data_loading.ipynb) | Xuất cache riêng tư, kiểm tra manifest, đọc mmap và đo thông lượng DataLoader |
| [04 · Huấn luyện baseline](notebooks/04_baseline_training.ipynb) | U-Net 2D, đường học và chọn checkpoint bằng validation |
| [05 · Đánh giá validation](notebooks/05_model_comparison.ipynb) | Đối chiếu các epoch và đo Dice, HD95 trên checkpoint đã chọn |
| [06 · Đánh giá test](notebooks/06_final_evaluation.ipynb) | Suy luận test, phục hồi lưới gốc và xuất Dice, HD95 |

Notebook 01 lưu kết quả khảo sát BraTS2020. Lần chạy notebook 02 sau khi sửa nhãn đã xử lý thành công và phục hồi chính xác mặt nạ sau sửa của 258 ca training. Lần chạy trước khi sửa hoàn thành 256/258 ca. Notebook 03 đã xác nhận đọc đủ ba cache riêng tư trên Kaggle. Baseline U-Net 2D đang chờ chạy thật. [Báo cáo sau sửa](results/02_data_preprocessing/preprocessing_statistics.json) · [Báo cáo trước sửa](https://github.com/xzviett/CV-brain-tumor-segmentation/blob/07b1f36/results/02_data_preprocessing/preprocessing_statistics.json)

## Cấu trúc kho

```text
.
├── config.py, dataset.py, audit_dataset.py, visualization.py, preprocessing.py
├── dataloader.py, baseline.py
├── data/
├── models/unet.py
├── docs/dataset.md
├── notebooks/01_dataset_exploration.ipynb
├── notebooks/02_data_preprocessing.ipynb
├── notebooks/02a_preprocessing_failure_analysis.ipynb
├── notebooks/03_data_loading.ipynb, 04_baseline_training.ipynb
├── notebooks/05_model_comparison.ipynb, 06_final_evaluation.ipynb
├── results/01_dataset_exploration/
│   ├── brats-training-metadata.json
│   ├── brats-validation-metadata.json
│   └── patient_statistics/
└── tests/
```

Các mô-đun Python cung cấp chức năng có thể dùng lại. Notebook giữ hình, bảng và diễn giải. Thư mục kết quả chứa [báo cáo audit và JSON theo bệnh nhân](results/01_dataset_exploration/). Dữ liệu MRI cục bộ đặt trong `data/`.

## Phát triển cục bộ trên Windows

Dùng Python 3.11.9 và môi trường `.venv` từ thư mục gốc. Windows dùng để sửa mã, kiểm tra cú pháp và chạy unit test trên mảng hoặc tensor nhỏ. Kiểm tra mô hình chỉ chạy một lượt forward/backward của U-Net thu nhỏ trên CPU. Kiểm thử I/O dùng tệp nhỏ trong thư mục tự dọn, dưới 10 MiB tổng cộng.

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe audit_dataset.py --help
```

Chạy notebook nghiên cứu, đọc và tiền xử lý BraTS2020 thật, tạo hoặc xác minh cache, đo thông lượng, huấn luyện và đánh giá trên Kaggle. Chỉ đưa mã, notebook, tài liệu và báo cáo JSON/CSV nhẹ lên GitHub. Cache, checkpoint và dự đoán thuộc runtime và Notebook Outputs riêng tư trên Kaggle.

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

### Chạy notebook tiền xử lý

`split_patients()` chia 369 mã có nhãn theo tỷ lệ 70/15/15 trong `config.py`. Training và validation nội bộ lấy phần nguyên, testing nhận phần còn lại, cho đúng 258/55/56 ca. Bốn ca EDA được giữ trong training. Các mã còn lại được sắp xếp rồi xáo trộn bằng seed 42. Notebook tính lại cùng phép chia khi chạy và chỉ dùng training cho thống kê. Tập validation chính thức gồm 125 ca không nhãn được giữ riêng.

Trong Kaggle CPU, nhập phiên bản mới nhất của notebook 02, gắn dữ liệu BraTS2020 và chạy các ô theo thứ tự trong giao diện. Ô đầu tìm bản sao kho mã hiện có hoặc tải kho công khai. Nếu đã có bản sao, đồng bộ mã có chính sách sửa nhãn trước khi chạy. Bật Internet nếu cần tải kho hoặc cài gói.

Kiểm tra số ca thành công, cảnh báo, hai ca sửa nhãn, tổng 22 voxel sửa có chủ đích, số voxel u mất do cắt và số mặt nạ phục hồi chính xác. Trường `complete` trong báo cáo tổng hợp các kiểm tra hoàn tất. Lưu phiên bản notebook có hình và bảng, đồng thời tải báo cáo `results/02_data_preprocessing/preprocessing_statistics.json` của cùng phiên chạy.

### Kết quả nạp dữ liệu trên Kaggle

| Tập | Bệnh nhân | Lát axial |
| --- | ---: | ---: |
| Training | 258 | 37.263 |
| Validation | 55 | 8.525 |
| Testing | 56 | 8.680 |
| **Tổng** | **369** | **54.468** |

Phép đo ban đầu nạp 256 lát trong 15,19 giây, gồm thời gian khởi động hai worker. Phép đo tiếp theo dùng batch size 8, 16 batch làm nóng và 128 batch đo cho mỗi cấu hình.

| Worker | Lát đo | Giây | Lát/giây |
| ---: | ---: | ---: | ---: |
| 0 | 1.024 | 108,55 | 9,43 |
| 2 | 1.024 | 4,11 | 249,43 |
| 4 | 1.024 | 2,68 | 381,81 |

Bốn worker đạt thông lượng cao nhất trong phiên đo và được chọn cho baseline. Các phép đo chạy tuần tự với cùng seed, nên những lượt sau có thể được hưởng lợi từ bộ đệm trang của hệ điều hành. [Báo cáo nạp dữ liệu](results/03_data_loading/data_loading.json)

### Chuẩn bị cache riêng tư trên Kaggle

1. Mở notebook 03 riêng tư trên Kaggle CPU và bật Internet. Ô thiết lập tự đồng bộ mã với `origin/main` và cài các gói còn thiếu. Để tạo cache, gắn dữ liệu BraTS2020 gốc và cấp quyền cho Kaggle Secret tên `KAGGLE_API_TOKEN`. Đường dẫn mặc định dùng bộ dữ liệu đã nêu ở trên.
2. Người vận hành chịu trách nhiệm tuân thủ giấy phép và điều khoản sử dụng gốc của BraTS2020. Trước khi tải dữ liệu dẫn xuất lên, PO phải xác nhận các điều khoản cho phép lưu dữ liệu đó trên Kaggle ở chế độ riêng tư. Sau khi xác nhận, đặt `UPLOAD_REAL_CACHE = True` và chạy phần A. Đây là công tắc duy nhất để xuất và tải cache lên.
3. Phần A lần lượt tạo `viettranxuan/brats2020-preprocessed-train`, `viettranxuan/brats2020-preprocessed-val` và `viettranxuan/brats2020-preprocessed-test`. Kiểm tra trạng thái và SHA-256 từng tệp tải lại trước khi xóa bản tạm của split đó. Khi lỗi, thư mục xuất có dữ liệu được giữ lại để kiểm tra. Lần chạy lại tự dọn các thư mục xuất rỗng. Dùng `SPLITS` để chọn những split còn thiếu. CLI 2.2.6 dùng lệnh tạo dataset mặc định riêng tư. [Tài liệu Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
4. Gắn ba dataset qua **Add Input**, giữ upload tắt và chạy phần B. DataLoader dùng mmap chỉ đọc ngay tại `/kaggle/input`. Lần xuất training dự kiến khoảng 15,59 GiB payload float32 và uint8 theo báo cáo tiền xử lý đã lưu, chưa kể header và bộ nhớ đĩa để xác minh từng tệp. Giới hạn upload và thời gian thực thi thực tế cần kiểm tra trong phiên Kaggle.

Manifest lưu nguồn và mã commit Git đầy đủ của mã xuất (40 ký tự cho SHA-1 hoặc 64 cho SHA-256), thông số tiền xử lý, tọa độ phục hồi và checksum từng tệp. Cache giữ MRI float32 `(Z, C, X, Y)` và mặt nạ uint8 `(Z, X, Y)`. Hai ca được sửa nhãn chỉ thuộc training. Validation và test luôn dùng toàn bộ lưới MRI gốc, bất kể mặt nạ. Số voxel u nằm ngoài hộp MRI chỉ dùng để chẩn đoán. Cache và suy luận held-out vì thế lớn hơn so với khi cắt.

### U-Net 2D baseline v1 trên Kaggle GPU

Notebook 04 dùng U-Net bốn mức với encoder 32/64/128/256 kênh, bottleneck 512, decoder 256/128/64/32. Mỗi khối gồm hai convolution 3 × 3, BatchNorm và ReLU. Mô hình dùng max pooling, transposed convolution, skip nối kênh và đầu ra bốn logit. Kênh MRI theo thứ tự T1, T1ce, T2, FLAIR. Lát training được đệm 0 tới 176 × 208 và mặt nạ int64 ánh xạ nhãn gốc 0/1/2/4 thành 0/1/2/3. Lát quá cỡ ở validation và test được đệm động đến bội số 16.

- Mở notebook 04 riêng tư, bật Internet, gắn đủ ba cache qua **Add Input** và chọn GPU trong **Settings → Accelerator**. Ô thiết lập yêu cầu CUDA và tự đồng bộ với `origin/main` trước khi nạp mô-đun dự án. Giữ `RESUME = None` cho lần chạy đầu. Cấu hình mặc định là 20 epoch, batch 8, Adam learning rate 0,0001, betas (0,9; 0,999), weight decay 0, seed 42 và bốn worker. Dùng CUDA AMP và pinned memory. Loss gồm 50% soft Dice foreground và 50% Cross Entropy. Xáo trộn tất cả lát training, kể cả lát không có u. Full-volume validation sau mỗi epoch chọn checkpoint có Mean Dice WT/TC/ET theo bệnh nhân cao nhất.
- Giữ phiên bản notebook riêng tư. Với phiên tương tác, dùng **Save Version → Quick Save** và bật lưu output files trong tùy chọn nâng cao. Xác nhận `results/checkpoints/unet2d/` trong tab Output có `best.pt` và `latest.pt`. Trong phiên mới, dùng **Add Input** để gắn Notebook Output của phiên trước. Khi tiếp tục huấn luyện, đặt `RESUME` tới `latest.pt` trên mount chỉ đọc, cạnh `best.pt`. Chọn **Save & Run All** khi muốn chạy phiên mới từ đầu hoặc từ checkpoint đã gắn. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
- Chạy notebook 05 rồi 06, đặt `TRAINING_OUTPUT` tới thư mục gốc của Notebook Output đã gắn. Notebook 05 đo Dice/HD95 trên 55 ca validation. Notebook 06 dùng cùng checkpoint cho 56 ca test, phục hồi dự đoán về lưới gốc rồi chấm điểm. JSON và CSV nằm trong `/kaggle/working/results/<tên_notebook>/`. Giữ checkpoint và dự đoán chỉ trong Notebook Outputs riêng tư.
