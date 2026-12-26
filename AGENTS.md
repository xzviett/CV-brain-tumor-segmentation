# Quy tắc phát triển

- Ưu tiên hiểu thuật toán và tái lập thí nghiệm. Giữ mã dễ đọc, dùng các mô-đun ở thư mục gốc và chỉ thêm lớp trừu tượng khi có nhu cầu cụ thể.
- Dùng Python 3.11 và môi trường `.venv` có sẵn trên Windows. Cài từ `requirements.txt` và chạy `python -m unittest discover -s tests -v` từ thư mục gốc. Dùng cùng các lệnh đó trên Kaggle.
- Viết tài liệu cho người đọc bằng tiếng Việt. Dùng tiếng Anh cho mã nguồn, định danh, chú thích, docstring và thông báo CLI.
- Giữ mã đọc và kiểm tra dữ liệu độc lập với mô hình. Chọn gốc dữ liệu bằng `--root` khi chạy `python audit_dataset.py`.
- Chỉ đọc dữ liệu MRI gốc. Dùng fixture nhỏ, xác định được và chạy ngoại tuyến cho kiểm thử. Giữ dữ liệu, môi trường ảo, checkpoint và báo cáo sinh tự động ngoài Git.
- Chờ PO duyệt trước khi commit hoặc push phần nền tảng dữ liệu BraTS2020.
