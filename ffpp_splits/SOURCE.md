# Split chuẩn FaceForensics++ (720/140/140 video)

- Nguồn: https://github.com/ondyari/FaceForensics/tree/master/dataset/splits
  (tải từ raw.githubusercontent.com, nhánh master, ngày 04/11/2026). Không sửa nội dung.
- Mỗi file là danh sách cặp ["target", "source"]; cả hai id trong một cặp luôn cùng subset, nên video fake
  `071_054.mp4` không chứa identity của subset khác.
- Đã kiểm tra: train 360 cặp / val 70 / test 70 → 720 / 140 / 140 video, id 000..999, không trùng giữa subset.
- Quyền sử dụng theo điều khoản của repo FaceForensics.
