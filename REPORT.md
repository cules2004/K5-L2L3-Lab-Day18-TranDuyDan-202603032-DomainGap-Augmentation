# Báo cáo Day 18 – Domain gap và augmentation

Mã số: 202603032

Link fork GitHub: [Repo Day 18](https://github.com/cules2004/K5-L2L3-Lab-Day18-TranDuyDan-202603032-DomainGap-Augmentation)

Nơi train và thiết bị: Google Colab, GPU CUDA (thiết bị `0`).

## 1. Dữ liệu và rà nhãn

Bài thực hành dùng YOLO26n để phát hiện hai lớp `car` và `person`. Trong 54 ảnh đường phố thật đã rà từ nhãn sơ bộ của YOLO26x, 30 ảnh dùng để huấn luyện và 24 ảnh dùng để so sánh các cấu hình. Bảng dưới ghi số khung mà lệnh `labels` đối chiếu với nhãn sơ bộ.

| Tập ảnh | Số ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | `car` sau rà | `person` sau rà |
|---|---:|---:|---:|---:|---:|---:|---:|
| `real_train` | 30 | 153 | 2 | 2 | 22 | 146 | 11 |
| `test_real` | 24 | 130 | 1 | 4 | 12 | 111 | 24 |

Ở `r047.jpg`, hai khung `car` cùng phủ lên phần nắp ca-pô của xe gắn camera ở đáy ảnh. Cả hai đã được xóa. Ca khó hơn là chiếc xe ở xa, bên trái giao lộ trong `r016.jpg`. Nó chỉ chiếm 13 × 14 pixel, sát ngưỡng kích thước hướng dẫn của lab. Nhãn sau rà có thêm một khung `car` cho chiếc xe này. [Ảnh r047](data/images/real_train/r047.jpg) · [Ảnh r016](data/images/test_real/r016.jpg)

## 2. Baseline và domain gap

Domain gap (điểm AP50): 66.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 39.5 | 56.3 | 22.6 | 86.8 |
| synth_only | 29.1 | 37.3 | 21.0 | 95.5 |

Khi chỉ học từ 448 ảnh CARLA, mô hình đạt 95,5 AP50 trên 24 ảnh mô phỏng và 29,1 trên 24 ảnh thật. Chênh lệch giữa hai tập là 95,5 − 29,1 = 66,4 điểm. Trên cùng tập ảnh thật, mô hình chỉ học từ 30 ảnh thật đạt 39,5 điểm, cao hơn 10,4 điểm so với mô hình chỉ học từ ảnh CARLA.

Trong `r028.jpg`, người đi ngang ở giữa ảnh chỉ rộng 19 pixel và nằm trong vùng tối của bãi đỗ xe. Mô hình có dự đoán đúng lớp với độ chồng khung IoU khoảng 0,63, nhưng điểm tin cậy chỉ là 0,0309. Vì thấp hơn ngưỡng hiển thị 0,25, người này xuất hiện với khung đỏ trong ảnh các ca bỏ sót. Ở ảnh mô phỏng `g001.jpg`, người mặc đồ cam nổi rõ trên nền đường sáng và trống. Hai ảnh cho thấy người đi bộ có thể khác nhau rõ rệt về độ tương phản với nền. [Ca bỏ sót của synth_only](results/synth_only_misses.jpg) · [Ảnh thật r028](data/images/test_real/r028.jpg) · [Ảnh CARLA g001](data/images/test_synth/g001.jpg)

## 3. Quá trình thử nghiệm

Cả bốn lượt dùng 30 ảnh thật, seed 0, kích thước đầu vào 480 và mục tiêu 400 bước huấn luyện. Mười tầng đầu được giữ cố định. Ảnh mô phỏng được lấy từ toàn bộ 448 ảnh theo seed và số lượng đã đặt. Các cấu hình để trống bộ lọc thời tiết và danh sách loại ảnh. Đối chiếu các tệp `train.txt` cho thấy 100 ảnh dùng ở `thu2`, `thu3` và `thu4` giống nhau và đều thuộc nhóm 200 ảnh của `thu1`.

| Lượt | Giả thuyết và thay đổi | Kết quả trên ảnh thật và quyết định |
|---|---|---|
| `thu1` | Thêm 200 ảnh mô phỏng vào 30 ảnh thật có thể giúp mô hình học thêm ví dụ cho cả hai lớp. | AP50 tăng từ 39,5 lên 47,4. Lượt tiếp theo giảm lượng ảnh mô phỏng để kiểm tra liệu 100 ảnh có giữ được mức tăng này. |
| `thu2` | Giảm từ 200 xuống 100 ảnh mô phỏng để tăng tỷ lệ ảnh thật trong tập train. | AP50 giảm 5,1 điểm xuống 42,3. AP50 người giảm từ 30,2 xuống 19,6. Giữ bộ 100 ảnh để đo riêng tác dụng của lật ngang. |
| `thu3` | Bật lật ngang với xác suất 50% để xe và người xuất hiện ở cả hai hướng. | AP50 tăng 1,8 điểm lên 44,1. AP50 xe đạt 65,5, cao nhất trong sáu lượt. Giữ phép lật và thử thêm Mosaic. |
| `thu4` | Thêm Mosaic với xác suất 50% để mô hình gặp vật thể ở nhiều vị trí và kích thước. | AP50 tăng 2,7 điểm lên 46,8. So với `thu3`, AP50 người tăng từ 22,7 lên 30,7 còn AP50 xe giảm từ 65,5 xuống 62,9. Khi xét chung hai lớp, `thu1` vẫn đứng đầu. |

Trong ảnh batch của `thu3`, ô `r046.jpg` cho thấy các xe ở làn đối diện đã chuyển từ bên trái sang bên phải sau khi lật, và khung bao vẫn đi theo từng xe. Ở ô dưới giữa của batch `thu4`, một cảnh đường phố thật nằm cạnh cảnh mô phỏng có người đứng trước xe buýt. Khung người vẫn bám vào phần thân nhìn thấy, còn vài chiếc xe ở mép ghép chỉ hiện một phần. Cột Aug trong bảng kết quả bằng 0 vì lật và Mosaic được áp dụng trong lúc huấn luyện. [Ảnh gốc r046](data/images/real_train/r046.jpg) · [Batch thu3](results/thu3_batch.jpg) · [Batch thu4](results/thu4_batch.jpg)

## 4. Kết quả và kết luận

Bảng dưới lấy từ lệnh `python scripts/lab.py compare`. Hai cột `car` và `person` là AP50 của từng lớp trên 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 39.5 | 56.3 | 22.6 | 48.1 | 69.9 | 86.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 29.1 | 37.3 | 21.0 | 24.4 | 78.6 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 47.4 | 64.5 | 30.2 | 49.6 | 78.8 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 46.8 | 62.9 | 30.7 | 50.4 | 72.3 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 44.1 | 65.5 | 22.7 | 51.1 | 75.0 | 98.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 42.3 | 65.1 | 19.6 | 48.1 | 76.5 | 99.8 |

**Cấu hình đã chọn là `thu1`** với 30 ảnh thật và 200 ảnh mô phỏng. AP50 thật đạt **47,4**, tăng **7,9 điểm** so với `real_only` (39,5). Cả hai lớp đều cải thiện. AP50 xe tăng từ 56,3 lên 64,5 và AP50 người tăng từ 22,6 lên 30,2. Nếu chỉ xét người đi bộ, `thu4` đạt 30,7 điểm, nhỉnh hơn `thu1` 0,5 điểm.

Khoảng cách AP50 chung giữa hai lượt dẫn đầu chỉ là 0,6 điểm. Cả sáu cấu hình được so trên cùng 24 ảnh thật, trong đó chỉ có 24 khung người, và mỗi cấu hình mới chạy một seed. Vì vậy thứ hạng có thể đổi trên một nhóm cảnh đường phố khác. Một tập ảnh thật giữ riêng sẽ giúp kiểm tra mức tăng 7,9 điểm sau khi đã chốt cấu hình.
