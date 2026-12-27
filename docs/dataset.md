# Dữ liệu BraTS2020

## Tổ chức theo bệnh nhân

BraTS2020 tập hợp MRI não trước phẫu thuật cho nghiên cứu phân đoạn u thần kinh đệm. Ban tổ chức đã đồng đăng ký các chuỗi ảnh về cùng mẫu giải phẫu, nội suy về độ phân giải đẳng hướng 1 mm và loại bỏ hộp sọ trước khi phát hành. Dự án đọc các thể tích của bản sao trên Kaggle theo lưới có sẵn. [Mô tả dữ liệu của CBICA](https://www.med.upenn.edu/cbica/brats2020/data.html) · [Bản sao trên Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)

| Tập | Đường dẫn tương đối từ thư mục gốc | Số bệnh nhân | Tệp kỳ vọng mỗi bệnh nhân |
| --- | --- | ---: | --- |
| Training | `BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData` | 369 | Bốn ảnh MRI và một mặt nạ phân đoạn |
| Validation chính thức | `BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData` | 125 | Bốn ảnh MRI |

Mỗi bệnh nhân có một thư mục. Tệp thường mang tên `<patient_id>_<modality>.nii` hoặc `<patient_id>_<modality>.nii.gz`. Mặt nạ theo quy ước `<patient_id>_seg`. BraTS giữ nhãn validation chính thức cho hệ thống đánh giá của thử thách. Khi đọc tập này, `segmentation` có giá trị `None`. [Quy trình đánh giá BraTS2020](https://www.med.upenn.edu/cbica/brats2020/tasks.html)

Trường hợp `BraTS20_Training_355` dùng `W39_1998.09.19_Segm.nii`. Tệp `config.py` chỉ định chính xác tên này. Nếu có thêm một ứng viên NIfTI cho mặt nạ, bộ tìm tệp báo lỗi để người dùng kiểm tra nguồn dữ liệu. Kiểm tra trước đây đã xác nhận metadata và giá trị nhãn của mặt nạ này. Quan sát trực quan lát cắt ngang 100 cho thấy mặt nạ có vẻ khớp với MRI tại lát đó. Mức quan sát này chỉ giới hạn ở lát đã xem.

## NIfTI, voxel và các chuỗi MRI

NIfTI lưu mảng giá trị ảnh cùng phần đầu tệp mô tả kích thước, kiểu lưu trữ, khoảng cách voxel và thông tin định vị trong không gian. Tệp `.nii.gz` đóng gói dữ liệu NIfTI bằng gzip. Một voxel là phần tử thể tích, tương tự pixel trong ảnh hai chiều nhưng có thêm chiều sâu. Chỉ số `(i, j, k)` chọn một phần tử của mảng. Khoảng cách và vị trí vật lý của các phần tử do metadata mô tả. [Đặc tả NIfTI](https://nifti.nimh.nih.gov/)

Bốn chuỗi cung cấp các kiểu tương phản bổ sung nhau ở cùng vị trí giải phẫu. Bộ nạp ghép chúng theo thứ tự T1, T1ce, T2, FLAIR. [Mô tả các chuỗi MRI của CBICA](https://www.med.upenn.edu/cbica/brats2020/data.html)

| Chuỗi | Vai trò khi đọc ảnh |
| --- | --- |
| T1 | Ảnh trọng số T1 trước tiêm, giúp quan sát cấu trúc giải phẫu và so sánh với T1ce. |
| T1ce | Ảnh trọng số T1 sau tiêm chất tương phản, giúp nhận diện vùng bắt thuốc. |
| T2 | Ảnh trọng số T2, làm nổi bật nhiều vùng giàu nước. |
| FLAIR | Biến thể trọng số T2 khử tín hiệu dịch não tủy, giúp quan sát vùng tăng tín hiệu quanh u. |

Bộ nạp trả MRI dưới dạng `float32` với thứ tự trục `(C, X, Y, Z)`. `C` là kênh, còn `X, Y, Z` là ba trục chỉ số của mảng NIfTI. Mặt nạ `uint8` dùng dạng `(X, Y, Z)`. Mảng giữ nguyên lưới voxel và áp dụng hệ số tỷ lệ của NIfTI nếu có. Giá trị nhãn sau khi áp dụng hệ số phải hợp lệ trước khi chuyển sang `uint8`.

## Hình học của thể tích

Ma trận affine \(A\) kích thước \(4 \times 4\) ánh xạ tâm voxel từ hệ chỉ số sang tọa độ vật lý. Ba cột đầu của phần tuyến tính biểu diễn bước dịch chuyển khi tăng một đơn vị trên từng trục mảng. Cột cuối chứa độ tịnh tiến của gốc. Hai ảnh cùng kích thước vẫn có thể khác vị trí hoặc hướng. So sánh affine của từng ảnh và mặt nạ trong một bệnh nhân giúp phát hiện trường hợp đó. [Hệ tọa độ và affine trong NiBabel](https://nipy.org/nibabel/coordinate_systems.html)

$$
\begin{bmatrix} x \\ y \\ z \\ 1 \end{bmatrix}
=
A \begin{bmatrix} i \\ j \\ k \\ 1 \end{bmatrix}.
$$

Khoảng cách voxel \((1,1,1)\,\mathrm{mm}\) nghĩa là hai tâm voxel liền kề cách nhau 1 mm dọc theo từng trục. Mã hướng `LPS` nghĩa là khi tăng lần lượt ba chỉ số của mảng, vị trí đi chủ yếu về trái, về phía sau và về phía trên của bệnh nhân. Đây là hướng của các trục mảng suy ra từ affine theo quy ước NiBabel. Sai số tuyệt đối dùng khi so sánh khoảng cách và từng phần tử affine là \(10^{-5}\). Khi header để trống đơn vị không gian, audit hiểu khoảng cách theo mm theo quy ước bộ dữ liệu.

## Nhãn phân đoạn và vùng đánh giá

Mỗi voxel trong mặt nạ có một nhãn. Bộ nạp giữ nguyên bốn giá trị gốc. [Nhãn BraTS2020 theo CBICA](https://www.med.upenn.edu/cbica/brats2020/data.html)

| Nhãn | Ý nghĩa |
| ---: | --- |
| 0 | Nền theo mặt nạ, bao gồm các voxel ngoài vùng u được đánh dấu |
| 1 | Lõi hoại tử và phần u không bắt thuốc (NCR/NET) |
| 2 | Phù quanh u (ED) |
| 4 | Phần u bắt thuốc tương phản (ET) |

Ba vùng đánh giá được tạo bằng cách lấy hợp các tập voxel có nhãn tương ứng. Với \(S_k=\{v\mid y(v)=k\}\), Whole Tumor là \(S_1\cup S_2\cup S_4\), Tumor Core là \(S_1\cup S_4\), và Enhancing Tumor là \(S_4\). Vì vậy \(\mathrm{ET}\subseteq\mathrm{TC}\subseteq\mathrm{WT}\). [Định nghĩa vùng đánh giá BraTS](https://www.med.upenn.edu/cbica/brats2020/tasks.html)

Các lớp có thể rất mất cân bằng vì mặt nạ gán nhãn nền cho cả phần não ngoài vùng u và vùng ngoài não. Một lớp như ET cũng có thể vắng mặt ở một bệnh nhân. Khi nền chiếm phần lớn thể tích, tỷ lệ voxel dự đoán đúng chung dễ bị chi phối bởi nền. Số đếm theo từng nhãn giúp xác định mức chênh lệch và kiểm tra các ca có vùng u nhỏ hoặc mặt nạ toàn nền.

## Quan sát đã xác minh và phạm vi audit

Theo kết quả kiểm tra có trước khi triển khai, cả 1.845 thể tích NIfTI của 369 bệnh nhân training đã qua kiểm tra metadata. Kích thước quan sát được là `(240, 240, 155)`, khoảng cách voxel `(1.0, 1.0, 1.0) mm`, hướng `LPS`, và các affine khớp giữa bốn chuỗi MRI và mặt nạ của từng bệnh nhân.

| Kiểu lưu trữ NIfTI | Số thể tích training |
| --- | ---: |
| `int16` | 1.411 |
| `uint8` | 255 |
| `float32` | 136 |
| `uint16` | 43 |

Các số trên mô tả kiểu lưu trữ trong tệp. Kiểu giá trị trả về khi nạp là `float32` cho MRI và `uint8` cho mặt nạ. Audit metadata trên bản sao Kaggle ghi nhận 369 bệnh nhân training với 1.845 thể tích và 125 bệnh nhân validation với 500 thể tích. Cả hai báo cáo ghi 0 lỗi và 0 cảnh báo. [Báo cáo training](../results/01_dataset_exploration/brats-training-metadata.json) · [Báo cáo validation](../results/01_dataset_exploration/brats-validation-metadata.json)

- **Metadata** kiểm tra số bệnh nhân, tên và khả năng mở tệp, header, hình dạng, khoảng cách, hướng, affine và kiểu lưu trữ số thực hoặc nguyên. Với `.nii`, audit kiểm tra cả độ dài tối thiểu của phần dữ liệu. Dùng chế độ full để kiểm tra việc đọc các voxel trong tệp nén.
- **Full** đọc từng thể tích theo thứ tự, kiểm tra giá trị không hữu hạn và nhãn ngoài tập cho phép, rồi đếm voxel theo lớp. MRI toàn số 0 hoặc có giá trị hằng và mặt nạ toàn nền được ghi cảnh báo. Phân bố toàn tập cộng các mặt nạ của bệnh nhân qua mọi kiểm tra lỗi, kể cả mặt nạ toàn nền. Tỷ phần dùng tổng số voxel được cộng làm mẫu số. Tập validation không có phân bố nhãn.

Khi danh sách tệp của một bệnh nhân bị thiếu hoặc có tệp trùng, CLI ghi lỗi của bệnh nhân đó và tiếp tục với bệnh nhân kế tiếp. Số lượng thể tích trong báo cáo chỉ tính những tệp đã mở và đọc được metadata.

CLI trả mã `0` khi không có lỗi toàn vẹn, `1` khi phát hiện lỗi toàn vẹn, và `2` khi tham số, cấu hình hay việc ghi báo cáo gặp lỗi. Báo cáo JSON phân biệt lỗi toàn tập, chi tiết theo bệnh nhân và các số liệu tổng hợp. Hai chế độ đã được kiểm thử trên dữ liệu tổng hợp. Audit toàn bộ voxel trên bản sao Kaggle và đánh giá chất lượng chú giải trên toàn thể tích vẫn còn mở.

Chạy `python audit_dataset.py --help` từ thư mục gốc để xem các tùy chọn. Các lệnh chạy trên Windows và Kaggle có trong [README](../README.md).
