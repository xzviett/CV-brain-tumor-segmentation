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
| [04 · Huấn luyện](notebooks/04_baseline_training.ipynb) | Baseline lịch sử, cấu hình và chạy tuần tự sáu mô hình còn lại |
| [05 · So sánh validation](notebooks/05_model_comparison.ipynb) | So sánh Dice, HD95, đường học và chi phí trên các checkpoint tương thích |
| [06 · Đánh giá test](notebooks/06_final_evaluation.ipynb) | Suy luận test, phục hồi lưới gốc và xuất Dice, HD95 |

Notebook 01 lưu kết quả khảo sát BraTS2020. Lần chạy notebook 02 sau khi sửa nhãn đã xử lý thành công và phục hồi chính xác mặt nạ sau sửa của 258 ca training. Lần chạy trước khi sửa hoàn thành 256/258 ca. Notebook 03 đã xác nhận đọc đủ ba cache riêng tư trên Kaggle. U-Net 2D đã hoàn thành 20 epoch trên Kaggle. Epoch 16 đạt Mean Dice validation 0,8365829101743841. Sáu kiến trúc còn lại đang chờ chạy. [Báo cáo sau sửa](results/02_data_preprocessing/preprocessing_statistics.json) · [Báo cáo trước sửa](https://github.com/xzviett/CV-brain-tumor-segmentation/blob/07b1f36/results/02_data_preprocessing/preprocessing_statistics.json)

## Cấu trúc kho

```text
.
├── config.py, dataset.py, audit_dataset.py, visualization.py, preprocessing.py
├── dataloader.py, baseline.py, experiments.py
├── data/
├── models/unet.py, models/segmentation.py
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
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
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

### So sánh bảy kiến trúc trên Kaggle GPU

| Model ID | Cấu hình thực tế | Canvas hoặc patch | Batch | Tham số |
| --- | --- | --- | ---: | ---: |
| unet2d | PyTorch U-Net lịch sử, bốn tầng 32/64/128/256, bottleneck 512 | 176 × 208 | 8 | 7.766.372 |
| unetpp2d | PyTorch U-Net++ với skip lồng và nối dày, 24/48/96/192/384 kênh | 176 × 208, bội số 16 | 8 | 5.092.996 |
| deeplabv3plus2d | SMP 0.5.x, ResNet-34 khởi tạo ngẫu nhiên, ASPP rates 12/24/36, output stride 16, decoder 128 kênh | 176 × 208, bội số 16 | 8 | 21.758.612 |
| swinunet2d | Swin U hai chiều dùng khối cửa sổ thường và dịch cửa sổ của Torchvision ở cả encoder và decoder, patch 4, width 48, cửa sổ 7, heads 3/6/12/24 | 192 × 224, bội số 32 | 4 | 6.791.608 |
| unet3d | PyTorch U-Net thể tích, 16/32/64/128/256 kênh | 64 × 64 × 64, bội số 16 | 2 | 5.649.204 |
| unetpp3d | PyTorch U-Net++ thể tích với skip lồng và nối dày, 16/32/64/128/256 kênh | 64 × 64 × 64, bội số 16 | 2 | 6.555.908 |
| swinunetr3d | MONAI 1.5.2 Swin UNETR, feature size 24, gradient checkpointing | 64 × 64 × 64, bội số 32 | 1 | 15.705.646 |

Tất cả mô hình nhận T1/T1ce/T2/FLAIR, trả bốn logits và khởi tạo ngẫu nhiên. Cố định 20 epoch, Adam learning rate 0,0001, betas (0,9; 0,999), weight decay 0, seed 42, CUDA AMP, 50% soft Dice trên ba lớp foreground và 50% Cross Entropy. Không dùng pretrained weights. Số tham số trong bảng được đếm từ cấu trúc của mô hình với PyTorch 2.10.0, Torchvision 0.25.0, SMP 0.5.0 và MONAI 1.5.2. Báo cáo huấn luyện đếm lại số tham số và ghi phiên bản thư viện, accelerator và revision thực tế. Số liệu chưa thu thập trong phiên U-Net 2D lịch sử vẫn là null trong báo cáo so sánh. [Báo cáo gốc U-Net 2D](results/04_baseline_training/training.json)

Training 2D đọc từng lát axial qua mmap, xáo trộn cả lát có và không có u. Canvas được đệm 0, không đổi kích thước ảnh. Training 3D đọc patch trực tiếp từ mmap theo layout tensor (C, Z, X, Y), dùng 516 mẫu mỗi epoch. Một nửa chỉ số chọn một bệnh nhân có u rồi chọn ngẫu nhiên lát dương tính và voxel u trên lát đó. Một nửa chọn bệnh nhân bất kỳ và tâm nền khi có. Patch tâm nền vẫn có thể chứa u. Mỗi mẫu xác định từ seed và chỉ số toàn phiên; DataLoader chạy mặc định 8 worker, prefetch 2, pinned memory và worker duy trì giữa các epoch. Version 1 vẫn ghi bốn worker. Dùng `WORKER_OVERRIDES` nếu kiểm tra RAM hoặc /dev/shm báo thiếu. Báo cáo ghi batch, patch, số mẫu, số bước cập nhật Adam thực tế và đỉnh bộ nhớ. Cùng số epoch có thể tạo ngân sách tính toán khác nhau.

Validation và test suy luận trên toàn lưới MRI gốc. Suy luận 2D bỏ đệm; suy luận 3D dùng MONAI trượt cửa sổ chồng 50%, hòa logits Gaussian và phục hồi nhãn gốc. Mặt nạ held-out chỉ dùng để chấm điểm và trình bày sau suy luận. Mean Dice theo bệnh nhân trên WT (1/2/4), TC (1/4) và ET (4) chọn best.pt. HD95 ở notebook 05–06 dùng phân vị 95 của khoảng cách bề mặt hai hướng theo mm. Khi hai vùng rỗng, Dice = 1 và HD95 = 0. Khi chỉ một vùng rỗng, Dice = 0 và HD95 không xác định; số ca xác định được ghi cùng kết quả tổng hợp. Test không dùng để chọn checkpoint.

### Chạy sáu mô hình còn lại

1. Mở notebook 04 riêng tư trên Kaggle, bật Internet và GPU, cấp quyền cho Secret \`KAGGLE_API_TOKEN\`. Gắn ba cache BraTS2020 hiện có và Notebook Output **Version 1** của \`viettranxuan/brain-tumor-segmentation-brats2020\` để đánh giá U-Net 2D lịch sử. Setup đồng bộ mã vào \`/tmp\`; các tệp thí nghiệm mới vẫn ở \`/kaggle/working/results\`.
2. Chạy setup, cấu hình, rồi ô \`run-all\`. Mặc định \`HOURS = 8\`, \`SAFETY_MINUTES = 30\`, \`REMOTE_BACKUP = True\` và \`BACKUP_EVERY_EPOCHS = 3\`. Đặt \`HOURS\` thấp hơn thời gian phiên còn lại. Preflight toàn cục dùng batch và kích thước thật của từng mô hình còn lại, thực hiện forward/backward, kiểm tra AMP và bước Adam, đo đỉnh GPU, kiểm tra RAM/shared memory và chạy suy luận đại diện. Runner mặc định dừng trước huấn luyện nếu một mô hình không đạt. Chỉ đổi \`WORKER_OVERRIDES\` hoặc chính sách preflight sau khi xem báo cáo \`preflight.json\`.
3. Runner dành riêng biên thời gian cho ghi, tải, đối chiếu và dọn tài nguyên. Epoch đầu dùng ước tính từ bước GPU và khối lượng train/validation. Epoch tiếp theo dùng thời gian đã đo của các epoch gần nhất, cộng dự phòng. Runner kiểm tra ở biên epoch, batch và bệnh nhân validation; epoch dở không được ghi là hoàn thành. Báo cáo ghi batch, số mẫu, bước cập nhật Adam, thời gian train/validation và bộ nhớ. \`epoch_io.json\` ghi thời gian ghi checkpoint và sao lưu đã đo trong phiên; thời gian tải của một backup cũ có thể không còn khả dụng sau khi khôi phục.
4. Mỗi mô hình mới có một Kaggle Dataset riêng tư \`viettranxuan/brats-checkpoint-<model_id>\`. CLI 2.2.6 tạo hoặc tạo phiên bản cho đúng một mô hình. Chu kỳ ba epoch giới hạn phần việc phải làm lại và tránh chi phí tải mỗi epoch. Runner cũng sao lưu khi mô hình hoàn tất và trước khi dừng có kế hoạch. Một bản sao chỉ được đánh dấu verified sau khi phiên bản sẵn sàng, quyền riêng tư được kiểm tra, rồi manifest, kích thước và SHA-256 của từng tệp tải lại đều khớp. Có retry giới hạn và thời hạn thao tác. Nếu không xác minh được, runner giữ bản commit cục bộ và dừng. Chạy một phiên ghi cho mỗi mô hình; không chạy đồng thời hai phiên cập nhật cùng dataset. [Kaggle CLI về dataset và phiên bản](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
5. Khi tiếp tục, dùng cùng cache và Secret; runner tự tìm checkpoint theo mô hình và có thể lùi về phiên bản từ xa liền trước nếu phiên bản mới nhất hỏng. Checkpoint chỉ xác nhận một thế hệ sau khi cả tệp latest và best hợp lệ và marker được ghi nguyên tử. Hai marker cục bộ giữ đường phục hồi đời trước; nếu best không đổi, thế hệ mới chỉ tham chiếu lại tệp đó. Notebook 05–06 đọc best qua resolver, hỗ trợ cả cặp Version 1 và thế hệ mới. Gắn các dataset checkpoint cần đánh giá hoặc Notebook Output tương thích. [Kaggle Notebooks và Notebook Outputs](https://www.kaggle.com/docs/notebooks)

Fingerprint tương thích gồm schema, kiến trúc, bố cục tensor tham số, thứ tự MRI, ánh xạ nhãn, loss, Adam/AMP, hình học, lấy mẫu/seed, checksum cache và phiên bản thư viện liên quan. Git SHA đầy đủ dùng để truy nguồn. Chỉnh README hoặc Markdown, số worker và thời lượng phiên không làm đổi fingerprint; số worker thực tế được ghi theo epoch. Chỉ tăng giới hạn epoch khi đặt \`EXTEND_TO_EPOCHS\` một cách chủ động. Checkpoint dạng cặp của pipeline bảy mô hình cũ chỉ được nhận từ revision đã rà soát khi cấu hình, cache, các phiên bản thư viện đã ghi và lịch sử nhất quán. U-Net 2D Version 1 được đối chiếu với báo cáo lịch sử, giữ nguyên tệp gốc và bỏ qua huấn luyện.

Kaggle giữ các phiên bản dataset đã tạo; theo dõi quota và dung lượng. Runner giữ tối đa hai thế hệ cục bộ đã commit và dùng một dataset riêng cho mỗi mô hình, nên sao lưu mô hình đang chạy không tải lại mô hình đã hoàn thành khác. Ngắt đột ngột chỉ được bảo vệ đến bản từ xa đã xác minh gần nhất. Thời gian truyền, quota và preflight GPU thực tế vẫn cần kiểm tra trên Kaggle. Sáu mô hình có thể cần nhiều phiên.
