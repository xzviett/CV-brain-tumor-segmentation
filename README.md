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

Quy trình đi từ NIfTI qua khảo sát, tiền xử lý và cache theo split đến huấn luyện bảy mô hình và đánh giá trên thể tích gốc.

| Notebook | Nội dung |
| --- | --- |
| [01 · Khảo sát dữ liệu](notebooks/01_dataset_exploration.ipynb) | MRI và mặt nạ, vùng WT/TC/ET, thống kê cường độ, mất cân bằng nhãn và so sánh giữa các ca |
| [02 · Tiền xử lý dữ liệu](notebooks/02_data_preprocessing.ipynb) | Chia tập, cắt động, Z-score theo chuỗi, kiểm tra phục hồi và thống kê tập training |
| [02a · Phân tích lỗi cắt MRI](notebooks/02a_preprocessing_failure_analysis.ipynb) | Tọa độ voxel u ngoài hộp cắt, lớp phủ ba mặt phẳng, liên thông và độ nhạy theo lề ở ca training 091 và 344 |
| [03 · Nạp dữ liệu](notebooks/03_data_loading.ipynb) | Xuất cache riêng tư, kiểm tra manifest, đọc mmap và đo thông lượng DataLoader |
| [04 · Huấn luyện](notebooks/04_baseline_training.ipynb) | Huấn luyện tuần tự và tự khôi phục thí nghiệm bảy mô hình |
| [05 · So sánh validation](notebooks/05_model_comparison.ipynb) | So sánh Dice, HD95, đường học và chi phí trên các checkpoint tương thích |
| [06 · Đánh giá test](notebooks/06_final_evaluation.ipynb) | Suy luận test, phục hồi lưới gốc và xuất Dice, HD95 |

Lần chạy notebook 02 sau khi sửa nhãn đã xử lý thành công và phục hồi chính xác mặt nạ sau sửa của 258 ca training. Lần chạy trước khi sửa hoàn thành 256/258 ca. Notebook 03 đã xác nhận đọc đủ ba cache riêng tư trên Kaggle. Trong thí nghiệm so sánh, cả bảy mô hình hoàn thành 20 epoch, sau đó được đánh giá trên 55 ca validation và 56 ca test. [Báo cáo tiền xử lý sau sửa](results/02_data_preprocessing/preprocessing_statistics.json) · [Báo cáo trước sửa](https://github.com/xzviett/CV-brain-tumor-segmentation/blob/07b1f36/results/02_data_preprocessing/preprocessing_statistics.json)

## Cấu trúc kho

```text
.
├── config.py, dataset.py, audit_dataset.py, visualization.py, preprocessing.py
├── dataloader.py, baseline.py, experiments.py
├── checkpoints.py, kaggle_checkpoints.py
├── data/
├── models/unet.py, models/segmentation.py
├── docs/dataset.md
├── notebooks/01_dataset_exploration.ipynb
├── notebooks/02_data_preprocessing.ipynb
├── notebooks/02a_preprocessing_failure_analysis.ipynb
├── notebooks/03_data_loading.ipynb, 04_baseline_training.ipynb
├── notebooks/05_model_comparison.ipynb, 06_final_evaluation.ipynb
└── results/
    ├── 01_dataset_exploration/
    ├── 02_data_preprocessing/
    ├── 02a_preprocessing_failure_analysis/
    ├── 03_data_loading/
    ├── 04_baseline_training/brats2020-comparison-v1/
    ├── 05_model_comparison/brats2020-comparison-v1/
    ├── 06_final_evaluation/brats2020-comparison-v1/
    └── historical_unet2d/
```

Các mô-đun Python triển khai quy trình dùng chung. Notebook giữ hình, bảng và diễn giải. Thư mục `results/` giữ các tệp có thể phân tích lại, từ báo cáo audit và JSON theo bệnh nhân đến báo cáo huấn luyện, validation và test. Dữ liệu MRI và bản checkpoint cục bộ đặt trong `data/`, ngoài Git. [Báo cáo khảo sát dữ liệu](results/01_dataset_exploration/)

## Phát triển cục bộ trên Windows

Dùng Python 3.11.9 và môi trường `.venv` từ thư mục gốc. Windows dùng để sửa mã và kiểm tra cú pháp, import và phụ thuộc.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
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

Bốn worker đạt thông lượng cao nhất trong phiên đo và được dùng cho U-Net 2D lịch sử. Thí nghiệm mới dùng tám worker theo cấu hình chung. Các phép đo chạy tuần tự với cùng seed, nên những lượt sau có thể được hưởng lợi từ bộ đệm trang của hệ điều hành. [Báo cáo nạp dữ liệu](results/03_data_loading/data_loading.json)

### Chuẩn bị cache riêng tư trên Kaggle

1. Mở notebook 03 riêng tư trên Kaggle CPU và bật Internet. Ô thiết lập tự đồng bộ mã với `origin/main` và cài các gói còn thiếu. Để tạo cache, gắn dữ liệu BraTS2020 gốc và cấp quyền cho Kaggle Secret tên `KAGGLE_API_TOKEN`. Đường dẫn mặc định dùng bộ dữ liệu đã nêu ở trên.
2. Người vận hành chịu trách nhiệm tuân thủ giấy phép và điều khoản sử dụng gốc của BraTS2020. Trước khi tải dữ liệu dẫn xuất lên, PO phải xác nhận các điều khoản cho phép lưu dữ liệu đó trên Kaggle ở chế độ riêng tư. Sau khi xác nhận, đặt `UPLOAD_REAL_CACHE = True` và chạy phần A. Đây là công tắc duy nhất để xuất và tải cache lên.
3. Phần A lần lượt tạo `viettranxuan/brats2020-preprocessed-train`, `viettranxuan/brats2020-preprocessed-val` và `viettranxuan/brats2020-preprocessed-test`. Kiểm tra trạng thái và SHA-256 từng tệp tải lại trước khi xóa bản tạm của split đó. Khi lỗi, thư mục xuất có dữ liệu được giữ lại để kiểm tra. Lần chạy lại tự dọn các thư mục xuất rỗng. Dùng `SPLITS` để chọn những split còn thiếu. CLI 2.2.6 dùng lệnh tạo dataset mặc định riêng tư. [Tài liệu Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
4. Gắn ba dataset qua **Add Input**, giữ upload tắt và chạy phần B. DataLoader dùng mmap chỉ đọc ngay tại `/kaggle/input`. Lần xuất training dự kiến khoảng 15,59 GiB payload float32 và uint8 theo báo cáo tiền xử lý đã lưu, chưa kể header và bộ nhớ đĩa để xác minh từng tệp. Giới hạn upload và thời gian thực thi thực tế cần kiểm tra trong phiên Kaggle.

Manifest lưu nguồn và mã commit Git đầy đủ của mã xuất (40 ký tự cho SHA-1 hoặc 64 cho SHA-256), thông số tiền xử lý, tọa độ phục hồi và checksum từng tệp. Cache giữ MRI float32 `(Z, C, X, Y)` và mặt nạ uint8 `(Z, X, Y)`. Hai ca được sửa nhãn chỉ thuộc training. Validation và test luôn dùng toàn bộ lưới MRI gốc, bất kể mặt nạ. Số voxel u nằm ngoài hộp MRI chỉ dùng để chẩn đoán. Cache và suy luận held-out vì thế lớn hơn so với khi cắt.

### So sánh bảy kiến trúc trên Kaggle GPU

| Model ID | Cấu hình thực tế | Canvas hoặc patch | Batch | Tham số |
| --- | --- | --- | ---: | ---: |
| unet2d | PyTorch U-Net, bốn tầng 32/64/128/256, bottleneck 512 | 176 × 208 | 8 | 7.766.372 |
| unetpp2d | PyTorch U-Net++ với skip lồng và nối dày, 24/48/96/192/384 kênh | 176 × 208, bội số 16 | 8 | 5.092.996 |
| deeplabv3plus2d | SMP 0.5.x, ResNet-34 khởi tạo ngẫu nhiên, ASPP rates 12/24/36, output stride 16, decoder 128 kênh | 176 × 208, bội số 16 | 8 | 21.758.612 |
| swinunet2d | Swin U hai chiều dùng khối cửa sổ thường và dịch cửa sổ của Torchvision ở cả encoder và decoder, patch 4, width 48, cửa sổ 7, heads 3/6/12/24 | 192 × 224, bội số 32 | 4 | 6.791.608 |
| unet3d | PyTorch U-Net thể tích, 16/32/64/128/256 kênh | 64 × 64 × 64, bội số 16 | 2 | 5.649.204 |
| unetpp3d | PyTorch U-Net++ thể tích với skip lồng và nối dày, 16/32/64/128/256 kênh | 64 × 64 × 64, bội số 16 | 2 | 6.555.908 |
| swinunetr3d | MONAI 1.5.2 Swin UNETR, feature size 24, gradient checkpointing | 64 × 64 × 64, bội số 32 | 1 | 15.705.646 |

Tất cả mô hình nhận T1/T1ce/T2/FLAIR, trả bốn logits và khởi tạo ngẫu nhiên. Cố định 20 epoch, Adam learning rate 0,0001, betas (0,9; 0,999), weight decay 0, seed 42, CUDA AMP, 50% soft Dice trên ba lớp foreground và 50% Cross Entropy. Không dùng pretrained weights. Số tham số trong bảng được đếm từ cấu trúc của mô hình với PyTorch 2.10.0, Torchvision 0.25.0, SMP 0.5.0 và MONAI 1.5.2. Báo cáo huấn luyện đếm lại số tham số và ghi phiên bản thư viện, accelerator và revision thực tế.

Training 2D đọc từng lát axial qua mmap, xáo trộn cả lát có và không có u. Canvas được đệm 0, không đổi kích thước ảnh. Training 3D đọc patch trực tiếp từ mmap theo layout tensor (C, Z, X, Y), dùng đúng 8 patch mỗi bệnh nhân, tổng cộng 2.064 patch mỗi epoch. Mỗi bệnh nhân có bốn lượt lấy tâm trong u và bốn lượt lấy tâm nền. Ca không có u dùng tâm nền cho cả tám lượt. Patch tâm nền vẫn có thể chứa u. Mỗi mẫu xác định từ seed và chỉ số toàn phiên; DataLoader tự đo 4 và 8 worker theo nhóm 2D/3D, prefetch 2, pinned memory và worker duy trì giữa các epoch. Dùng `MODEL_OVERRIDES` cho `workers` hoặc `batch_size` của riêng mô hình nếu preflight báo giới hạn phần cứng. Báo cáo ghi batch, patch, số mẫu, số bước cập nhật Adam thực tế và đỉnh bộ nhớ. Cùng số epoch có thể tạo ngân sách tính toán khác nhau.

Validation và test suy luận trên toàn lưới MRI gốc. Suy luận 2D bỏ đệm; suy luận 3D dùng MONAI trượt cửa sổ chồng 50%, hòa logits Gaussian và phục hồi nhãn gốc. Mặt nạ held-out chỉ dùng để chấm điểm và trình bày sau suy luận. Mean Dice theo bệnh nhân trên WT (1/2/4), TC (1/4) và ET (4) chọn checkpoint tốt nhất. HD95 ở notebook 05–06 dùng phân vị 95 của khoảng cách bề mặt hai hướng theo mm. Khi hai vùng rỗng, Dice = 1 và HD95 = 0. Khi chỉ một vùng rỗng, Dice = 0 và HD95 không xác định; số ca xác định được ghi cùng kết quả tổng hợp. Test không dùng để chọn checkpoint.

### Chạy thí nghiệm bảy mô hình

1. Trong notebook Kaggle riêng tư, bật Internet và GPU, gắn ba cache đã có và cấp quyền cho Secret `KAGGLE_API_TOKEN`. Nhập notebook 04 từ `main` → **Save Version → Save & Run All** → chờ. Mã từ `origin/main` nằm ở `/tmp/CV-brain-tumor-segmentation`. Kết quả thí nghiệm nằm ở `/kaggle/working/results/brats2020-comparison-v1`.
2. Notebook kiểm tra manifest và cohort qua memory mapping. Trước khi huấn luyện, runner khôi phục checkpoint, so sánh 4/8 worker theo thứ tự đảo chiều cho mỗi nhóm 2D/3D, warm-up trước khi đo ba batch thật, gồm forward, loss, backward và Adam qua GradScaler. Runner cũng đo suy luận đại diện cho mọi mô hình chưa hoàn thành. Bảng preflight ghi shape, nhãn, VRAM, shared memory và **ước tính** thời lượng epoch. Báo cáo training ghi thời gian **đo** và số bước Adam thành công. Một lỗi preflight chặn lượt huấn luyện và hiện trong báo cáo.
3. Mặc định `HOURS = 8` tính từ ô đầu, gồm setup, kiểm tra cache và khôi phục. Dành 30 phút cho lưu, truyền, tải đối chiếu, tạo báo cáo và dọn tài nguyên. Runner cho thử epoch đầu khi còn hơn 5 phút trước vùng dự phòng. Từ epoch tiếp theo, runner dùng median thời gian train, validation và ghi checkpoint đã đo. Deadline được kiểm tra ở biên batch, giữa bệnh nhân validation và trước khi ghi epoch. Epoch dở bị bỏ qua. `training.json`, `training.csv`, báo cáo tổng hợp, biểu đồ và `session.json` lưu các kết quả khả dụng. Ngân sách phiên do người chạy đặt, còn GPU quota do Kaggle quản lý.
4. Mỗi mô hình, kể cả U-Net 2D, có một dataset riêng tư `viettranxuan/brats2020-comparison-v1-<model_id>`. Kaggle CLI 2.2.6 tự tạo một phiên bản khởi tạo chỉ chứa dấu nhận dạng, xác thực quyền riêng tư qua GetDataset rồi cập nhật sau mỗi ba epoch, khi hoàn thành hoặc trước khi dừng theo kế hoạch. Runner kiểm tra quyền riêng tư, phiên bản cố định, kích thước và SHA-256 từng tệp tải lại. Nếu sao lưu lỗi, runner dừng và giữ checkpoint đã commit cục bộ. Chỉ chạy một phiên ghi vào cùng namespace tại một thời điểm. [Kaggle CLI 2.2.6](https://github.com/Kaggle/kaggle-cli/blob/v2.2.6/src/kaggle/cli.py)
5. Lặp lại **Save & Run All** để tiếp tục. Runner tìm phiên bản tương thích mới nhất và có thể lùi về đời trước nếu tệp hỏng. Checkpoint `latest` lưu trạng thái model, Adam và GradScaler để tiếp tục. Checkpoint `best` được chọn trên validation. Notebook 05 và 06 tự khôi phục checkpoint riêng tư qua Kaggle API. Notebook 05 đánh giá validation. Notebook 06 đánh giá test cho mô hình đủ epoch và minh họa các ca trên lưới gốc. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

Fingerprint kiểm tra namespace, kiến trúc và layout tham số, loss, tối ưu, hình học, lấy mẫu, phiên bản thư viện và checksum manifest cache. Git SHA đầy đủ dùng truy nguồn. Số worker và thời lượng phiên có thể thay đổi khi tiếp tục. Thay batch size làm đổi cấu hình huấn luyện và cần thiết lập phù hợp trước khi tạo checkpoint. Chỉ tăng số epoch một cách chủ động.

Kaggle có thể ngắt phiên trước ngân sách cấu hình hoặc vì giới hạn lưu trữ và tốc độ truyền. Phiên bị ngắt đột ngột tiếp tục từ bản sao checkpoint đã xác minh gần nhất. Một số GPU cũ có thể thiếu hỗ trợ trong bản PyTorch CUDA đi kèm. Notebook kiểm tra phép tính CUDA trước preflight. [Báo cáo tương thích P100 của Kaggle](https://github.com/Kaggle/docker-python/issues/1546)

### Kết quả U-Net 2D lịch sử

Thí nghiệm U-Net 2D ban đầu hoàn thành 20 epoch với bốn worker. Epoch 16 đạt Mean Dice validation tốt nhất **0,8365829101743841**. JSON, CSV và hình đường học gốc được lưu tại [results/historical_unet2d](results/historical_unet2d/). Kaggle Notebook Output Version 1 được giữ nguyên. Namespace mới chỉ chọn checkpoint và tổng hợp số liệu từ thí nghiệm bảy mô hình.


### Kiểm tra hiệu năng và kết thúc phiên

U-Net 2D lịch sử và bản so sánh đều đặt mô hình trên một GPU, giữ kiến trúc 7.766.372 tham số, batch 8, Adam, AMP và loss. Bản lịch sử dùng bốn worker, còn lần gặp sự cố dùng tám. Cả hai đều mở mmap theo lát và đồng bộ khi đọc loss; bản so sánh gọi thêm GradScaler get_scale hai lần mỗi batch và cập nhật thanh tiến độ mỗi batch. Phiên mới gom loss trên thiết bị, giữ kiểm tra số hữu hạn trước khi ghi epoch và đếm bước Adam qua hook. Validation dùng Dice với phép so sánh nhãn trực tiếp và kiểm tra dự đoán FP32 trước khi chọn batch suy luận lớn hơn.

Trong phiên báo lỗi, epoch 1 mất 359,6 giây training và 133,3 giây validation. Sau báo cáo lỗi quyền riêng tư ở khoảng giây 1601, Kaggle vẫn hiển thị Running quá giây 4000. Mã cũ gọi hàm shutdown có thể chờ pin-memory thread vô hạn, nhưng log sự cố không xác định được thao tác chờ sau báo cáo. Phiên mới ghi trạng thái cleanup riêng, giới hạn việc kết thúc DataLoader và thu hồi nhóm tiến trình do lệnh Kaggle tạo trên Linux, rồi ghi báo cáo trước khi báo lỗi. Việc hoàn tất phiên do Kaggle điều phối bên ngoài notebook. [PyTorch DataLoader 2.11.0](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/data/dataloader.py)

Đọc preflight.json, performance.json, training.csv, epoch_io.json và session.json để so sánh thời gian train, validation, checkpoint, upload, xác minh và cleanup. Mốc khoảng 150 giây mỗi epoch là mục tiêu điều tra theo mô tả thực nghiệm lịch sử, cần đo lại trên Kaggle. Checkpoint epoch 3 hiện có, nếu tìm thấy, được kiểm tra quyền riêng tư, phiên bản và SHA-256 trước khi tiếp tục epoch 4.


### Hai GPU và chuyển tiếp checkpoint 3D

Notebook 04 tự đo phương án một và hai GPU. DDP phù hợp khi có trình khởi chạy và vòng huấn luyện theo từng rank. Notebook dùng DataParallel cho training để giữ một DataLoader, một optimizer, một AMP scaler và một tiến trình ghi checkpoint. Global batch giữ nguyên. Loss tổng hợp thống kê Dice và Cross Entropy trước khi chuẩn hóa. BatchNorm trên hai GPU dùng thống kê từng replica, và running buffers do replica chính cập nhật. Global batch 1 chạy train trên một GPU.

Validation dùng FP32 và hai nhóm bệnh nhân không giao nhau khi probe hai GPU nhanh hơn và khớp nhãn tham chiếu. Cỡ batch cửa sổ được đo riêng cho từng mô hình. Báo cáo ghi chiến lược, GPU, batch, mẫu, throughput, thời gian validation và VRAM. Số đo thực trên Kaggle quyết định cấu hình.

Checkpoint 3D trong namespace hiện tại được kiểm tra với cả cấu hình mới và đúng cấu hình 516 patch trước đây. Mô hình đã đủ epoch tiếp tục được bỏ qua. Model dở dang giữ history, Adam, AMP scaler và checkpoint best, rồi chuyển sang 2.064 patch ở epoch tiếp theo. Marker và báo cáo ghi rõ điểm chuyển tiếp. Kaggle lưu phiên bản mới và giữ phiên bản trước.


### Đánh giá độc lập với notebook 05 và 06

Nhập từng notebook từ `main`, chọn GPU, bật Internet, gắn ba cache tiền xử lý và cấp Secret
`KAGGLE_API_TOKEN` của tài khoản sở hữu checkpoint. Chọn **Save Version → Save & Run All**.
Mỗi notebook dùng API chỉ đọc, khôi phục lần lượt checkpoint `latest` đủ 20 epoch cùng `best`,
rồi dọn tệp tải tạm. Notebook 05 chấm 55 bệnh nhân validation và kiểm tra chênh lệch với Dice đã lưu.
Notebook 06 chấm riêng 56 bệnh nhân test bằng trọng số đã chọn trên validation.
Phiên bản Kaggle và SHA-256 của `best` được ghi trong cả hai báo cáo để đối chiếu.

Kết quả nằm trong `/kaggle/working/results/<tên_notebook>/brats2020-comparison-v1/`.
`comparison.json` và `comparison.csv` tổng hợp theo mô hình. Mỗi thư mục mô hình có
`evaluation.json` và `evaluation.csv` với provenance, lịch sử huấn luyện và chỉ số từng bệnh nhân.
Notebook 06 giữ hai lát dự đoán dạng nén trong JSON để tạo hình thống nhất giữa các mô hình.
Nếu chạy lại cùng thư mục kết quả hoặc gắn output đánh giá riêng tư từ một phiên trước, notebook
có thể dùng lại báo cáo khớp revision, cache, môi trường và checkpoint. Một phiên mới có thể
tự đánh giá từ đầu bằng các dataset huấn luyện hiện có.

Bản lưu của thí nghiệm bảy mô hình gồm báo cáo huấn luyện, validation và test. Notebook 05 và 06
giữ bảng và hình từ Kaggle. Báo cáo validation và test có JSON/CSV tổng hợp và theo từng bệnh nhân,
cùng phiên bản checkpoint và SHA-256 của `best`. Trên 55 ca validation, chênh lệch tuyệt đối lớn nhất
giữa Mean Dice đánh giá lại và điểm chọn checkpoint là khoảng 3,27 × 10⁻⁸, dưới ngưỡng 0,001.
Notebook 04 trong kho là bản để chạy lại. Báo cáo tải về ghi lại phiên huấn luyện đã hoàn tất.
[Huấn luyện](results/04_baseline_training/brats2020-comparison-v1/) · [Validation](results/05_model_comparison/brats2020-comparison-v1/) · [Test](results/06_final_evaluation/brats2020-comparison-v1/)

Bảng tốc độ tách suy luận khỏi chấm chỉ số, tải checkpoint và vẽ hình. Probe lấy cấu hình từ
validation trước khi chạy test. Trong các lần chạy đã lưu, `unet3d` dùng 516 patch mỗi epoch,
`unetpp3d` chuyển từ 516 sang 2.064 patch tại epoch 10, còn `swinunetr3d` dùng 2.064 patch từ đầu.
Số bước tối ưu, phần cứng và chiến lược GPU khác nhau giữa các mô hình. Khi diễn giải bảng,
cần tính đến các chênh lệch này cùng với kiến trúc.
