
# Đề tài: Thiết kế hệ thống nhận diện thú cưng (chó và mèo) tích hợp chatbot tư vấn
# Mục tiêu đề tài:
## 	Xây dựng mô hình CNN (Convolutional Neural Network) có khả năng phân loại ảnh thú cưng với độ chính xác cao.
## 	Xây dựng chatbot có bộ nhớ hội thoại (conversation memory) để tư vấn chăm sóc động vật.
##  Thiết kế giao diện web trực quan, thân thiện với người dùng.
## 	 Duy trì lịch sử nhận diện đến 20 phiên gần nhất) để người dùng tra cứu lại.
# Phạm vi nghiên cứu: 6 lớp
<img width="839" height="421" alt="image" src="https://github.com/user-attachments/assets/d54c767a-249f-4cb0-9799-9912651e4493" />
# Kết quả kiểm thử
## Đăng nhập
<img width="975" height="1010" alt="image" src="https://github.com/user-attachments/assets/75fb56fb-5bd3-4364-a611-a243bada02e0" />
## Test độ hiệu quả
<img width="975" height="263" alt="image" src="https://github.com/user-attachments/assets/f2a46720-d355-431a-bfa2-7151788efdac" />
<img width="909" height="192" alt="image" src="https://github.com/user-attachments/assets/bbadc33d-a7d9-4944-a4cb-925ed614c770" />
## Test chức năng sử dụng chat bot
<img width="975" height="568" alt="image" src="https://github.com/user-attachments/assets/c4efaa32-d9d2-40e5-94cc-289379c95222" />
## Tets chức năng đánh giá
<img width="975" height="974" alt="image" src="https://github.com/user-attachments/assets/a7d34e5b-22f9-491d-8ca4-2b8b3f4e1a45" />
## Trang xem thống kê dành cho admin
<img width="975" height="548" alt="image" src="https://github.com/user-attachments/assets/9f8ab7c5-1841-4dbe-a8ff-82c4547fd6bf" />
# Ưu điểm
•	Độ chính xác và tính ổn định cao
•	Khả năng chống Overfitting mạnh mẽ
o	Hệ thống được trang bị các kỹ thuật Augmentation hiện đại nhất hiện nay như Mixup, CutMix và Label Smoothing. điều này giúp mô hình không chỉ học vẹt các bức ảnh mà thực sự hiểu được các đặc trưng (features) của từng giống loài.
•	Sự kết hợp hoàn hảo giữa Computer Vision và NLP:
o	Không dừng lại ở việc gán nhãn, hệ thống còn đóng vai trò là một chuyên gia. Việc tích hợp Gemini API giúp chuyển đổi các thông số khô khan từ file knowledge_base.json thành những lời khuyên có tính cá nhân hóa và đầy đủ cảm xúc.
•	Trải nghiệm người dùng (UX) tối ưu
# Nhược điểm
•	Phụ thuộc vào kết nối Internet:
o	Do phần trí tuệ ngôn ngữ dựa trên Gemini API, hệ thống yêu cầu kết nối mạng liên tục để có thể trò chuyện với Bot.
•	Hạn chế về số lượng giống loài (Scalability):
o	Hiện tại mô hình chỉ tập trung tối ưu cho 6 lớp đối tượng chính. Để mở rộng ra hàng trăm giống chó mèo khác nhau, hệ thống cần một bộ dữ liệu lớn hơn và tài nguyên tính toán mạnh hơn để tái huấn luyện.
•	Độ trễ khi sử dụng TTA:
o	Vì mỗi ảnh được dự đoán tới 7 lần (TTA x7) để lấy kết quả chính xác nhất, nên thời gian phản hồi sẽ chậm hơn một chút (khoảng 0.5 - 1 giây) so với việc dự đoán đơn lẻ.



