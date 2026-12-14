# Tài nguyên nặng lưu trữ trên Google Drive

Các tệp dữ liệu lớn, tài liệu PDF tham khảo và repo phụ không đưa lên GitHub (đã cấu hình trong `.gitignore`) để giữ repository nhẹ. Khi chạy thực nghiệm trên Colab hoặc khôi phục môi trường đầy đủ, tải các phần sau từ Google Drive vào đúng vị trí tương đối trong thư mục dự án:

## 1. Tài liệu tham khảo PDF (gốc dự án `/`)
- `Doc*.pdf` (~71 MB, 22 tệp PDF gồm `DocThesisTienDanh.pdf`, `DocProposalCcvn2027.pdf`, `DocRef01..21*.pdf`)
  - *Ghi chú*: Đã được lập chỉ mục trong NotebookLM Docs (`2b16496c-94ac-490a-9913-3a74e3747182`).

## 2. Dữ liệu pipeline & thực nghiệm (`DataAndOther/`)
- `DataAndOther/Data01*` (`Data01OcrCleanVol1.txt`, `Data01OcrCleanVol2.txt`, `Data01BlockExtracted.json`, `Data01BlockSpeciesStructured.json`, `Data01OcrUnusualChars.txt`) — ~27 MB
- `DataAndOther/Data02*` (Ground truth, tập khối loài, từ điển SymSpell/Unigram/Bigram/Compounds/Whitelist) — ~17 MB
- `DataAndOther/Data03*` (`Data03Prep01..06*`, `Data03PrepPages.json`, `Data03PrepSpecies*.json`, trong đó `Data03Prep06SpeciesFinal.jsonl` ~51 MB) — ~142 MB
- `DataAndOther/Data04*` (`Data04CrawlNames.json`, `Data04Enrich01..06*.jsonl`) — ~50 MB
- `DataAndOther/Exp03SpeciesWithPagesV2.json` — ~19 MB
- `DataAndOther/Pipe03Correct04EvalReport.txt` — ~897 KB

## 3. Ứng dụng triển khai (`DataAndOther/AppDeploy/`)
- `DataAndOther/AppDeploy/` (chứa repo riêng và `init.sql` ~34 MB) — lưu riêng trên Drive / repo riêng của AppDeploy.
