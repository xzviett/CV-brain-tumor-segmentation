# Quy tắc phát triển

- Viết thuật toán có thể dùng lại trong các mô-đun Python ở thư mục gốc. Giữ cấu trúc đơn giản và tách mã đọc dữ liệu khỏi mô hình.
- Đặt tên notebook theo thứ tự nghiên cứu, dạng `01_dataset_exploration.ipynb`. Trình bày câu hỏi, phương pháp, mã chạy, kết quả và diễn giải trong notebook.
- Giữ hình, bảng và đầu ra có ý nghĩa từ thí nghiệm thật khi commit notebook. Không bịa kết quả hoặc trình bày đầu ra tổng hợp như kết quả trên dữ liệu thật.
- Lưu kết quả có thể dùng lại dưới `results/<tên_notebook>/`. Giữ dữ liệu gốc, môi trường ảo, checkpoint và thông tin xác thực ngoài Git.
- Viết giải thích nghiên cứu bằng tiếng Việt. Dùng tiếng Anh cho mã nguồn, định danh, chú thích, docstring và thông báo CLI.
- Dùng Python 3.11 và `.venv` trên Windows. Chạy `python -m unittest discover -s tests -v` với fixture tổng hợp. Dùng Kaggle cho thí nghiệm trên BraTS2020 thật.
- Không tạo `PROJECT_CONTEXT.md` hoặc tài liệu tương đương chỉ để theo dõi tiến độ.
