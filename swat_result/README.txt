KẾT QUẢ SWaT CHẠY TRÊN MODAL — swat-t1102

Chỉ dùng seed 0–19 cho cả 7 thực nghiệm: 140 lượt chạy, 100 epoch/lượt.
Kết quả chính: sheet "20 seeds" trong comparison.xlsx.

comparison.xlsx có 3 sheet:
  10 seeds: tổng hợp seed 0–9, dùng để tham khảo.
  20 seeds: tổng hợp seed 0–19, đặt cạnh kết quả paper.
  Per seed: đủ 140 lượt chạy, gộp cả 7 phương pháp; không có seed từ 20 trở lên.

metadata.json: chỉ chứa các tham số cấu hình chung của lần chạy SWaT.
environment.txt: phiên bản thư viện trong môi trường Modal.
additional_checks/: kiểm tra ngưỡng trên scores Cutout đã lưu của seed 0–19; không train lại.

CÁCH ĐỌC SỐ LIỆU
Hai sheet tổng hợp dùng đơn vị phần trăm, trung bình và độ lệch chuẩn mẫu (ddof=1).
Delta = Modal − paper, tính bằng điểm phần trăm. Paper báo cáo 10 lần chạy.
Sheet Per seed hiển thị F1 dưới dạng phần trăm; giá trị số bên trong vẫn là xác suất 0–1.
Cờ train loss > 0,68 là một tiêu chí kiểm tra; vẫn giữ đủ 20 seed mỗi phương pháp.
Epoch chọn được suy ra từ log đã làm tròn, có thể khác checkpoint được chọn bằng loss đầy đủ.
Validation lấy ngẫu nhiên 20% cửa sổ test; đánh giá cuối dùng toàn bộ test, gồm cả validation.
Ngưỡng z-score trong [−3,3), bước 0,01, được tối ưu trên nhãn test riêng cho từng metric.

Paper: CutAddPaste, KDD 2024, Table 3, DOI 10.1145/3637528.3671739.
Các file gốc trong artifacts/ được giữ nguyên.
