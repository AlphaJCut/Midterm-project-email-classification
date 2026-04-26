# Knowledge Base

Tài liệu này mô tả nguồn gốc dữ liệu dùng để huấn luyện mô hình phân loại email trong project.

## Nguồn dữ liệu

Knowledge Base được xây dựng từ 2 dataset công khai trên Kaggle:

**1. PuruSinghvi Email Spam Classification**
- Link: https://www.kaggle.com/datasets/purusinghvi/email-spam-classification-dataset
- Slug: `purusinghvi/email-spam-classification-dataset`
- File: `combined_data.csv` (~83.000 email)
- Cột: `text`, `label` (0 = ham, 1 = spam)
- Nội dung: tổng hợp từ TREC 2007 Public Corpus và Enron-Spam Dataset.

**2. SpamAssassin Email Classification**
- Link: https://www.kaggle.com/datasets/ganiyuolalekan/spam-assassin-email-classification-dataset
- Slug: `ganiyuolalekan/spam-assassin-email-classification-dataset`
- File: `spam_assassin.csv` (~6.000 email)
- Cột: `Email Text`, `Target` (0 = ham, 1 = spam)
- Nội dung: trích từ Apache SpamAssassin Public Corpus.

## Lý do chọn 2 dataset này

- PuruSinghvi lớn, cho đủ dữ liệu để model học tốt.
- SpamAssassin nhỏ hơn nhưng có email raw với header và HTML nguyên bản, giúp test pipeline tiền xử lý.
- Hai nguồn khác giai đoạn, khác format nên kết hợp lại model generalize tốt hơn so với chỉ dùng một dataset.

## Cách lấy dữ liệu về máy

Project tự động download qua Kaggle API (xử lý trong `backend/utils.py`). Các bước:

1. Cài thư viện: `pip install kaggle`
2. Lấy API token tại https://www.kaggle.com/settings, tải file `kaggle.json`
3. Đặt file vào:
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
   - Linux/macOS: `~/.kaggle/kaggle.json` (nhớ `chmod 600`)
4. Chạy `python backend/train.py` — script sẽ tự tải 2 dataset vào thư mục `data/`.

## Chuẩn hóa dữ liệu

Hai dataset có schema khác nhau nên cần chuẩn hóa về cùng format trước khi merge:

| Bước | Xử lý |
|---|---|
| 1 | Đọc 2 file CSV, đổi tên cột về `text` và `label` |
| 2 | Convert label về kiểu int (0/1), bỏ các dòng có label không hợp lệ |
| 3 | Thêm cột `source` để biết mỗi email đến từ dataset nào |
| 4 | `pd.concat` hai dataset |
| 5 | Bỏ trùng lặp theo cột `text` |

Kết quả được export ra `data/knowledge_base.csv` gồm 4 cột: `text`, `label`, `source`, `label_name`.

## Cấu trúc file trong thư mục data/

```
data/
├── combined_data.csv        # dataset 1 tải từ Kaggle (git-ignored)
├── spam_assassin.csv        # dataset 2 tải từ Kaggle (git-ignored)
└── knowledge_base.csv       # dữ liệu đã merge + chuẩn hóa
```

File `knowledge_base.csv` là bản dữ liệu cuối cùng được đưa vào pipeline tiền xử lý NLP và TF-IDF để train model. Nó cũng là file có thể mở bằng Excel để kiểm tra trực tiếp nội dung dữ liệu nhóm đã dùng.

## Giấy phép

Cả 2 dataset đều public trên Kaggle, được phép dùng cho mục đích học thuật. Enron-Spam đã được anonymize từ năm 2003, SpamAssassin được Apache Foundation công khai chính thức.
