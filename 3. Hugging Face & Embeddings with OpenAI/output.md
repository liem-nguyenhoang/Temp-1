# Hugging Face & Embeddings with OpenAI — Ôn phỏng vấn AI Engineer

## 1. Phạm vi và cách học

Tài liệu hợp nhất kiến thức cốt lõi của hai khóa **Working with Hugging Face** và **Introduction to Embeddings with the OpenAI API**. Nội dung được tổ chức lại thành một hệ thống từ chọn model, inference đến embeddings, tìm kiếm và vector database; kèm phân tích ứng dụng, lỗi thường gặp, câu hỏi phỏng vấn và system design.

Nguồn chính là hai bản tổng hợp cấp khóa và 17 `Summary.txt` của các bài học. Hai bản tổng hợp cấp khóa cho biết đã đối chiếu transcript và slide; bản hợp nhất này dựa trên các bản đó, không tự nhận đã đọc độc lập toàn bộ transcript/PDF. Các phần production, đánh giá, security và system design là **mở rộng** để vận dụng trong phỏng vấn.

> **Cảnh báo phiên bản:** Model ID, license, giá, giới hạn token, availability và API của OpenAI, Hugging Face, Chroma có thể thay đổi. Code là ví dụ học tập, không khẳng định đã chạy trên mọi phiên bản; khóa phiên bản dependencies, kiểm tra tài liệu và benchmark trước khi triển khai. Không coi score của model là xác suất đúng đã được hiệu chỉnh.

**Lộ trình:** đọc mục 2–5 để nắm Hugging Face; mục 6–10 cho embedding và ứng dụng; mục 11–14 cho vector DB, đánh giá và production; mục 15–18 để luyện phỏng vấn.

### Câu trả lời trong 60 giây

> Hugging Face là hệ sinh thái để tìm, chia sẻ và sử dụng model, dataset và ứng dụng; Transformers cung cấp pipeline hoặc Auto classes để chạy inference. Embedding model như OpenAI chuyển text thành vector; ta dùng metric như cosine để tìm nội dung liên quan, gợi ý hoặc phân loại. Với corpus lớn, vector database lưu và lập chỉ mục vector cùng metadata; ANN đánh đổi một phần độ chính xác để giảm độ trễ. Trong một hệ RAG, tôi parse và chunk tài liệu, embed và index, sau đó xác thực người dùng, retrieve nội dung được phép, tùy chọn rerank và yêu cầu LLM trả lời kèm nguồn. Tôi đánh giá retrieval, answer quality, bảo mật, latency và chi phí riêng; similarity cao không bảo đảm câu trả lời đúng.

```text
Hugging Face Hub ──→ chọn model + tokenizer + dataset theo task / license
                           │
                           └──→ inference / fine-tuning / evaluation

INGEST  tài liệu → parse/OCR → chunk + metadata → embedding → vector index
QUERY   user → auth → query embedding → retrieve/filter → rerank
      → context + nguồn → QA hoặc LLM → câu trả lời / abstain

Các nhánh khác từ embedding: tìm kiếm ngữ nghĩa, recommendation, classification.
```

## 2. Hugging Face: hệ sinh thái và lựa chọn model

### 2.1. Các thành phần

| Thành phần | Vai trò | Không nên nhầm với |
|---|---|---|
| Hugging Face Hub | Nơi khám phá, lưu trữ và chia sẻ model, dataset, ứng dụng | Một model duy nhất |
| Model repository / model card | Weights, cấu hình, tài liệu và có thể cả tokenizer; card nêu task, cách dùng, giới hạn | Chứng nhận model chính xác hoặc an toàn |
| Dataset repository / dataset card | Chia sẻ dữ liệu, schema, nguồn và thông tin sử dụng | Bộ test đại diện cho mọi ứng dụng |
| Spaces | Chia sẻ/host demo và ứng dụng AI | Bản thân model |
| Transformers | Thư viện tải và sử dụng pretrained models, bao gồm inference và training | Hub hoặc một dịch vụ inference |
| Datasets | Thư viện tải, xử lý dữ liệu; dataset thông thường dùng Apache Arrow | Bảo đảm các split không bị leakage |
| Inference Providers | Truy cập model qua nhà cung cấp chạy inference từ xa | Luôn miễn phí hoặc luôn hỗ trợ mọi model |

**Pretraining** học tham số từ dữ liệu lớn; **fine-tuning** tiếp tục cập nhật model hoặc adapter cho task/domain; **inference** dùng model hiện có để dự đoán. Dùng pretrained model không bắt buộc fine-tune.

### 2.2. Chọn model và dataset

1. Xác định task, đầu vào/đầu ra, ngôn ngữ, domain, độ dài và tiêu chí thành công; ví dụ model sentiment tiếng Anh không mặc nhiên phù hợp review tiếng Việt.
2. Tìm trên Hub theo task/modality/ngôn ngữ; phân biệt **base model** với model đã fine-tune cho classification, QA hoặc instruction/chat.
3. Đọc model card: intended use, limitations, training data, benchmark/metric, context window, tokenizer, kích thước, license và điều kiện truy cập. Lượt tải cao không thay cho evaluation.
4. Đọc dataset card: nguồn, quyền dùng, phương pháp gán nhãn, schema, bias, PII, số lượng, phân phối và các split thực có.
5. Đánh giá trên tập dữ liệu đại diện: chất lượng theo nhóm, latency, throughput, bộ nhớ và chi phí. Pin revision model/tokenizer và dependency để có thể tái lập.

**Train** để học tham số; **validation** để chọn model, prompt, threshold/hyperparameter; **test** độc lập cho đánh giá cuối. Tránh trùng tài liệu, cùng người dùng hoặc dữ liệu tương lai lọt giữa các split khi điều đó làm sai lệch bài toán thực.

### 2.3. Local và remote inference

| | Tự chạy/local | Inference qua provider |
|---|---|---|
| Compute | Tự cấp CPU/GPU, RAM/VRAM, scale và giám sát | Provider vận hành compute; phụ thuộc mạng/provider |
| Dữ liệu | Có thể giữ trong hạ tầng kiểm soát nếu cấu hình đúng | Input có thể rời hạ tầng; kiểm tra chính sách dữ liệu |
| Chi phí | Phần cứng, cloud, điện, vận hành; không mặc định miễn phí | Theo model/provider/usage và hợp đồng |
| Phù hợp | Cần kiểm soát cao hoặc workload ổn định | Thử nhanh, tải biến động hoặc thiếu GPU |

Local có thể là server/cloud tự quản, không nhất thiết là laptop. Lựa chọn theo dữ liệu, SLA, chất lượng, khả năng vận hành và tổng chi phí thực tế.

## 3. Transformers pipeline, tokenizer và Auto classes

### 3.1. Pipeline

`pipeline` đóng gói **preprocessing → inference → postprocessing**. Đây là cách tạo baseline nhanh, nhưng vẫn cần kiểm tra model card, input dài và chất lượng.

```python
from transformers import pipeline

generator = pipeline(
    "text-generation", model="openai-community/gpt2", device=-1
)
results = generator(
    "What if AI", max_new_tokens=20, do_sample=True, num_return_sequences=2
)
for result in results:
    print(result["generated_text"])
```

`max_new_tokens` giới hạn token được sinh thêm; `max_length` trong text generation thường tính cả input lẫn output. `num_return_sequences` quy định số kết quả; sampling có thể tạo kết quả khác nhau. GPT-2 ở đây chỉ minh họa completion, không mặc nhiên là chat/instruction model. Tải model lần đầu cần mạng và tài nguyên phù hợp.

### 3.2. Tokenizer

- Token là đơn vị model xử lý, không nhất thiết bằng một từ hay ký tự. Chi phí/giới hạn thường tính theo token, không theo số ký tự.
- Tokenizer áp dụng quy tắc của checkpoint: normalization nếu có, chia subword, ánh xạ sang `input_ids`, thêm special tokens; tạo `attention_mask` và các trường khác tùy model.
- **Padding** làm các chuỗi trong batch cùng độ dài; attention mask giúp model phân biệt phần đệm. **Truncation** cắt input dài và có thể làm mất bằng chứng.
- Dùng tokenizer tương thích với model/revision. Sai vocabulary, special tokens hoặc xử lý cặp câu có thể cho tensor hợp lệ nhưng kết quả sai.

### 3.3. Auto classes

`AutoTokenizer` và `AutoModel...` tải implementation phù hợp cấu hình checkpoint. `AutoModel` thường là base model trả hidden states; nó không tự là classifier/QA hoàn chỉnh. Các head phổ biến: `AutoModelForSequenceClassification`, `AutoModelForQuestionAnswering`, `AutoModelForCausalLM`, `AutoModelForSeq2SeqLM`. Head đúng tên vẫn cần checkpoint được huấn luyện phù hợp.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
model.eval()

batch = tokenizer(
    ["This is useful.", "I dislike this."],
    padding=True, truncation=True, return_tensors="pt",
)
with torch.inference_mode():
    logits = model(**batch).logits
    probs = torch.softmax(logits, dim=-1)  # Single-label classification.
for row in probs:
    index = row.argmax().item()
    print(model.config.id2label[index], row[index].item())
```

`eval()` và `inference_mode()` phục vụ inference, không hiệu chỉnh confidence. Với multi-label, thường dùng sigmoid và threshold theo nhãn tùy cách huấn luyện, không máy móc dùng softmax. Nếu dùng GPU, đưa model và tất cả input tensors đến cùng device.

**Chọn công cụ:** `pipeline` thuận tiện để thử nhanh; Auto classes phù hợp khi cần tùy biến tensor, batching, logits, device và threshold. Cũng có thể truyền model/tokenizer đã tải vào pipeline.

### 3.4. Datasets trong Python

```python
from datasets import load_dataset

data = load_dataset("IVN-RIN/BioBERT_Italian", split="train")
print(data.column_names)
filtered = data.filter(lambda row: " bella " in row["text"])
sample = filtered.select(range(min(2, len(filtered))))
```

`load_dataset` không chỉ định split thường trả `DatasetDict`; có split thường trả `Dataset`. `filter` chọn hàng theo điều kiện; `select` chọn theo index. Kiểm tra schema và tên split thay vì giả định. Streaming trả `IterableDataset` có đặc tính và giới hạn khác, không mặc định dùng `len`/`select` như trên.

## 4. Các tác vụ NLP với Hugging Face

### 4.1. Text classification

| Bài toán | Đầu vào → đầu ra | Lưu ý |
|---|---|---|
| Sentiment | Văn bản → positive/negative hoặc tập nhãn khác | Chú ý domain, ngôn ngữ, sarcasm và imbalance |
| Grammatical acceptability | Câu → chấp nhận được/không | Phân loại khác sửa ngữ pháp |
| QNLI | Câu hỏi + câu ứng viên → quan hệ entailment | Không trực tiếp trích xuất câu trả lời |
| Zero-shot classification | Văn bản + candidate labels → nhãn/score | Phụ thuộc model, cách viết và tập nhãn |

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)
print(classifier("I dislike pineapple on pizza"))
```

Zero-shot không có nghĩa model chưa từng được train: nhiều pipeline dùng model NLI đã huấn luyện để so input với hypothesis tạo từ nhãn. `multi_label=False` so sánh nhãn cạnh tranh; `multi_label=True` đánh giá từng nhãn độc lập theo cách pipeline triển khai. Kiểm tra `id2label`, model card và thứ tự input; `LABEL_0` không có ý nghĩa chung.

Score cao không mặc định là xác suất đúng đã calibration. Chọn threshold và phương án **abstain/chuyển người kiểm tra** trên validation set theo chi phí false positive/false negative. Đánh giá precision, recall, F1 từng lớp và confusion matrix; đừng chỉ dùng accuracy khi nhãn mất cân bằng.

### 4.2. Text summarization

| | Extractive | Abstractive |
|---|---|---|
| Cách làm | Chọn câu/đoạn từ nguồn | Sinh cách diễn đạt mới |
| Ưu điểm | Dễ đối chiếu nguyên văn | Linh hoạt, cô đọng |
| Rủi ro | Chọn thiếu điều kiện/ngữ cảnh vẫn làm sai ý | Hallucination, sai số hoặc bỏ sót |

`pipeline("summarization")` có thể dùng checkpoint seq2seq phù hợp như `sshleifer/distilbart-cnn-12-6`; `min_new_tokens`/`max_new_tokens` tính token sinh thêm. Không giả định bất kỳ model extractive nào cũng tương thích pipeline sinh văn bản; `extractive-model` trong summary là placeholder.

Văn bản dài hơn context cần chia theo token/cấu trúc và có thể tóm tắt nhiều tầng, sau đó kiểm tra ý xuyên chunk. ROUGE đo overlap với reference, không đủ kết luận factuality; bổ sung đánh giá độ bao phủ, trung thực, tính mạch lạc và human review khi rủi ro cao.

### 4.3. Document question answering

- **Extractive QA:** dự đoán span trong context; câu trả lời là đoạn trích.
- **Generative QA:** sinh câu trả lời, có thể tổng hợp/diễn đạt lại nhưng có nguy cơ bịa.
- **Retrieval + QA/RAG:** tìm các đoạn liên quan rồi extract hoặc generate; retrieval đúng chưa bảo đảm câu trả lời đúng.
- `pipeline("question-answering")` xử lý text context; không mặc định hiểu layout PDF. Task API `document-question-answering` có thể là pipeline khác cho ảnh tài liệu/layout tùy checkpoint.

Quy trình PDF: `pypdf.PdfReader` → `page.extract_text()` → kiểm tra trang rỗng/thứ tự/bảng; PDF scan cần OCR → chunk, giữ số trang và nguồn → retrieve/QA → hiển thị bằng chứng. Dùng checkpoint QA đã fine-tune, ví dụ `distilbert/distilbert-base-cased-distilled-squad`, chứ không giả định base checkpoint đã có QA head được huấn luyện.

Model extractive có thể vẫn chọn một span khi **không có đáp án**. Cần tập test no-answer, threshold/abstain phù hợp, trích dẫn và xác nhận của con người cho HR, tài chính, pháp lý. Không coi score cao nhất giữa các trang là bằng chứng chắc chắn.

## 5. Phân biệt các phương pháp xây ứng dụng AI

| Phương pháp | Thay đổi gì? | Phù hợp | Giới hạn |
|---|---|---|---|
| Prompting | Instructions/context khi inference | Nhanh thử task mới | Giới hạn context, không tự có dữ liệu cập nhật |
| Retrieval/RAG | Thêm bằng chứng được truy xuất vào context | Tri thức thay đổi, cần nguồn | Phụ thuộc ingestion, quyền, retrieval và generation |
| Fine-tuning | Cập nhật tham số hoặc adapter bằng dữ liệu | Hành vi/định dạng/domain cần học từ ví dụ | Tốn dữ liệu/đánh giá; không thay thế kiểm soát nguồn hoặc cập nhật tức thời |
| Embedding classification | So vector text với vector mô tả nhãn hoặc classifier trên embedding | Baseline phân loại, ít nhãn | Nhãn gần nhất có thể vẫn sai, cần đánh giá |

Đây là các lựa chọn có thể kết hợp; không có lựa chọn mặc định tốt nhất. Model, vector DB và LLM giữ vai trò khác nhau: **model embedding tạo vector, index tìm ứng viên, LLM có thể sinh câu trả lời**.

## 6. Embeddings và không gian vector

### 6.1. Khái niệm

Embedding là vector số thực được model học từ input:

$$
f_\theta(x)=\mathbf{v}=[v_1,v_2,\ldots,v_d]\in\mathbb{R}^{d}
$$

`d` là số chiều cho một cấu hình đầu ra, không trực tiếp bằng độ dài input. Các điểm gần nhau theo metric có thể có quan hệ hữu ích theo mục tiêu huấn luyện, nhưng *liên quan* không đồng nghĩa *đồng nghĩa*, đúng sự thật hoặc được phép truy cập. Một chiều riêng lẻ không nhất thiết biểu diễn một khái niệm dễ hiểu.

Embedding hỗ trợ semantic search, recommendation, classification và RAG. Nó có thể thất bại với phủ định, con số, mã hiếm, đa nghĩa, ngôn ngữ hoặc domain ngoài tập huấn luyện. Hai vector **cùng số chiều chưa chắc cùng không gian**: cần model/version, dimension, preprocessing và quy ước query/document tương thích.

Theo tài liệu model trong nguồn khóa học, `text-embedding-3-small` có mặc định **1.536 chiều**, `text-embedding-3-large` **3.072 chiều**; thế hệ 3 hỗ trợ tham số `dimensions` để giảm chiều. Đây là cấu hình cụ thể, không phải mọi OpenAI embedding đều 1.536 chiều. Benchmark chất lượng/chi phí trước khi giảm chiều; kiểm tra tài liệu hiện hành.

### 6.2. Tạo vector bằng OpenAI API

Cài `openai`; đặt `OPENAI_API_KEY` bằng biến môi trường hoặc secret manager, không đưa key vào source. Ví dụ gọi API thực và có thể phát sinh phí.

```python
from openai import OpenAI

client = OpenAI()
texts = ["Chỉ đường đến siêu thị", "Tìm đường đến cửa hàng"]
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts,
)

# index ánh xạ vector về đúng vị trí input.
vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
print(len(vectors), len(vectors[0]), response.usage.total_tokens)
```

- Batch nhiều input có thể giảm request overhead nhưng vẫn chịu giới hạn token/input, tổng token, số input và rate limit hiện hành.
- Lưu mapping document ID ↔ input ↔ response index ↔ vector. Embed corpus một lần và tái sử dụng; embed lại chunk khi nội dung thay đổi.
- Kiểm tra input rỗng/quá dài, lỗi auth/quota/timeout. Retry có giới hạn kèm backoff/jitter cho lỗi tạm thời; không che lỗi bằng kết quả giả.
- Đếm token theo tokenizer phù hợp, không ước lượng giới hạn bằng số ký tự. Lưu model/version, dimension và phiên bản preprocessing/chunking.

## 7. Similarity, distance và trực quan hóa

### 7.1. Metric

Với hai vector khác 0:

$$
\operatorname{cos}(a,b)=\frac{a\cdot b}{\|a\|_2\|b\|_2},\qquad
\operatorname{cosine\ distance}(a,b)=1-\operatorname{cos}(a,b)
$$

| Metric | Công thức | Cách đọc |
|---|---|---|
| Cosine similarity | `a·b / (||a|| ||b||)` | Càng lớn càng cùng hướng; 1 cùng hướng, 0 vuông góc, -1 ngược hướng |
| Cosine distance | `1 - cosine_similarity` | Càng nhỏ càng gần; không xác định với vector 0 |
| Dot product | `Σ aᵢbᵢ` | Phụ thuộc hướng và độ lớn |
| Euclidean/L2 distance | `sqrt(Σ(aᵢ-bᵢ)²)` | Càng nhỏ càng gần; phụ thuộc độ lớn |

Nếu **cả query và document đều L2-normalized**, dot product = cosine và `||a-b||² = 2 - 2 × cosine`; ranking lý tưởng tương đương, nhưng score và threshold khác nhau. Không tự normalize nếu magnitude mang thông tin cần thiết. Khi dùng vector DB, kiểm tra metric, score là similarity hay distance, chiều sắp xếp và phép biến đổi cụ thể.

```python
from scipy.spatial import distance

print(distance.cosine([1, 0], [1, 0]))  # 0.0: cùng hướng
print(distance.cosine([1, 0], [0, 1]))  # 1.0: vuông góc
```

Không có ngưỡng cosine chung hay bảo đảm score là xác suất. Chọn threshold bằng validation data đại diện cho model, corpus, query và chi phí lỗi.

### 7.2. Exact top-k và t-SNE

Brute force: embed query → tính distance đến mọi corpus vector → sắp tăng theo distance → lấy `k`. Tính distance tốn khoảng `O(Nd)`; sort toàn bộ `O(N log N)`, có thể dùng partial selection. Đây là ground truth hữu ích để so với ANN.

t-SNE chiếu vector nhiều chiều xuống 2D/3D để **khám phá** cluster; `perplexity` phải nhỏ hơn số mẫu. Kết quả phụ thuộc hyperparameter/khởi tạo và có thể làm méo cấu trúc toàn cục, khoảng cách và kích thước cluster. Biểu đồ đẹp không chứng minh retrieval tốt và không mặc định nên dùng vector 2D để search.

## 8. Semantic search và chuẩn bị dữ liệu

### 8.1. Luồng tìm kiếm

1. Chuẩn bị document, parse/clean, chia chunk; lưu ID, title, source, vị trí, version, quyền và metadata liên quan.
2. Embed các chunk bằng model/cấu hình đã chọn; lưu vector một lần trong index.
3. Embed query tương thích, tìm top-k; thực thi filter được tin cậy, tùy chọn kết hợp lexical và rerank.
4. Trả kết quả cùng nguồn và score/distance có ý nghĩa; với RAG, đưa các đoạn được phép vào context cho LLM.

| Tìm kiếm | Mạnh | Điểm cần lưu ý |
|---|---|---|
| Lexical/keyword | Exact match, mã sản phẩm, thuật ngữ hiếm | Có thể bỏ sót paraphrase; khả năng xử lý lỗi chính tả tùy cấu hình |
| Dense/semantic | Paraphrase, liên quan ngữ nghĩa | Có thể nhầm mã, số, phủ định hoặc domain |
| Hybrid | Kết hợp hai loại tín hiệu, ví dụ hợp nhất thứ hạng bằng RRF | Tốn thêm cấu hình, latency; phải đo chất lượng |

Reranker đánh giá lại một tập ứng viên nhỏ với model phù hợp, thường cải thiện thứ tự nhưng tăng latency/chi phí. Đừng dùng score retrieval làm bằng chứng rằng nguồn chính xác hoặc câu trả lời đúng.

### 8.2. Enrichment và chunking

**Enriched embedding** đưa thông tin có ích vào chuỗi embed, ví dụ `Headline: ...\nTopic: ...\nKeywords: ...`. Có thể làm rõ ý định, nhưng tăng token và rủi ro nhiễu, nhãn sai, rò rỉ dữ liệu hoặc lấn át nội dung. Dùng template/version ổn định; so sánh có/không enrichment trên cùng evaluation set.

- Chunk quá lớn: nhiều chủ đề, khó xác định bằng chứng; quá nhỏ: mất ngữ cảnh, tăng số vector.
- Overlap giúp bảo toàn ý ở ranh giới nhưng tăng chi phí và hit trùng; thử theo cấu trúc tài liệu, token limit và bài toán.
- Lưu `document_id`, `chunk_id`, nguồn/trang/vị trí và version. Deduplicate, giới hạn số chunk mỗi document hoặc lấy thêm parent/neighbor context khi cần.
- Với model yêu cầu encoder/prefix khác nhau cho query và document, dùng đúng quy ước của model; không tự giả định cùng cách encode.

## 9. Recommendation và classification bằng embeddings

### 9.1. Recommendation

**Item-to-item:** embed item hiện tại và các item ứng viên → tìm vector gần nhất → loại item hiện tại và item đã xem theo ID → xếp hạng. Có thể enrich bằng title, topic, keywords.

**Theo lịch sử:** trung bình vector `u = (1/m) Σ vᵢ` hoặc weighted mean `u = Σ(wᵢvᵢ)/Σwᵢ`, với tổng trọng số khác 0. Sau đó so với item chưa xem. Vector trung bình có thể làm mất các sở thích khác nhau hoặc bằng 0; một cách khác là query từng item, gộp/deduplicate rồi rerank — **không tương đương** tính trung bình.

Cold-start user: onboarding hoặc popular items; cold-start item: content embedding. Kết hợp freshness, diversity, business rules hoặc collaborative signals nếu cần. Đánh giá Recall@K/NDCG@K trên dữ liệu theo thời gian, CTR/conversion, diversity và A/B test phù hợp; tránh dùng tương tác tương lai để dự đoán quá khứ.

### 9.2. Zero-shot classification theo nhãn embedding

1. Viết mô tả cho mỗi nhãn, ví dụ “bài báo về AI, phần mềm và phần cứng”.
2. Embed từng mô tả và văn bản cần phân loại bằng cấu hình tương thích.
3. Chọn nhãn có similarity cao nhất/distance thấp nhất; thêm threshold hoặc margin để xử lý unknown.
4. Đánh giá trên dữ liệu gán nhãn; thử wording, ngưỡng, nhãn chồng lấn và multi-label.

Zero-shot ở đây là không huấn luyện classifier riêng trên ví dụ gán nhãn của task, không phải embedding model chưa từng học gì. Nhãn gần nhất vẫn có thể sai ngay cả khi input ngoài phạm vi; score không tự là probability. Nếu có dữ liệu nhãn, so sánh với k-NN hoặc classifier supervised trên embedding. **Clustering** là gom nhóm không giám sát, khác classification theo schema nhãn.

**So với zero-shot NLI của Transformers:** cả hai đều không yêu cầu train classifier riêng cho tập nhãn ở thời điểm sử dụng, nhưng một bên so vector text–label, bên kia thường đánh giá quan hệ input–hypothesis bằng model NLI. Score, chi phí và failure mode khác nhau.

## 10. Vector database và ANN

Vector database/index lưu và tìm vector gần nhất, thường quản lý ID, metadata, filter và vòng đời dữ liệu. Có thể dùng dedicated vector DB, search engine, thư viện index hoặc relational DB có extension như pgvector. Không phải mọi vector DB đều là NoSQL; SQL hay NoSQL không tự quyết định tốc độ.

Một record điển hình: `id`, vector, document hoặc reference, `source`, `tenant_id`, version và metadata phục vụ filter. Document đầy đủ có thể lưu trong document field hoặc external store tùy hệ thống; không nhét secret/PII không cần thiết vào metadata.

| | Exact k-NN | ANN: HNSW, IVF... |
|---|---|---|
| Kết quả | Đúng top-k theo metric trên tập được tìm | Xấp xỉ, có thể bỏ sót |
| Trade-off | Baseline dễ kiểm chứng; tốn tính toán khi dữ liệu lớn | Thường giảm latency, đổi bằng recall/index cost |
| Đánh giá | Ground truth cho ANN | Recall so với exact, latency, throughput, memory |

HNSW là graph nhiều tầng để điều hướng giữa các vector. Tăng độ rộng tìm kiếm như `ef_search` thường tăng recall và latency; tham số build ảnh hưởng thời gian build và memory. Benchmark trên cùng corpus, metric, filter và workload.

$$
\operatorname{ANN\ Recall@k}=\frac{|\operatorname{ANN}_k\cap\operatorname{Exact}_k|}{k}
$$

Giả sử có đủ `k` kết quả hợp lệ; nếu không, quy định denominator theo ground truth thực tế. **ANN recall** so top-k xấp xỉ với top-k chính xác; **retrieval Recall@k** so kết quả với tài liệu liên quan được gán nhãn. Hai metric không giống nhau.

**Ước lượng memory:** `N × dimension × bytes/component`. Một triệu vector × 1.536 × float32 (4 byte) ≈ **6,144 GB** thập phân (~5,72 GiB) dữ liệu vector thô; chưa tính index, metadata, document, replica, object overhead hay backup. Số khoảng 13 kB/vector trong bài không phải hằng số chung.

Managed và self-hosted cần so tổng chi phí, vận hành, SLA, backup, tính năng filter/hybrid, multi-tenancy, data residency và compliance; không thể kết luận chỉ từ nhãn open-source/commercial.

## 11. Thực hành ChromaDB

### 11.1. Collection, embedding function và thêm dữ liệu

Ví dụ sau dùng `PersistentClient` và OpenAI embedding function cho cả document lẫn query. Cài `chromadb`, cấu hình `OPENAI_API_KEY`; gọi API có thể phát sinh phí. **Tạo collection mới** trong thư mục thử nghiệm; chạy lại với cùng tên sẽ lỗi, không phải ví dụ idempotent. Tham số cấu hình phụ thuộc phiên bản Chroma.

```python
import os
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

client = chromadb.PersistentClient(path="./chroma_demo")
embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.environ["OPENAI_API_KEY"],
    model_name="text-embedding-3-small",
)
collection = client.create_collection(
    name="movie_demo_v1",
    embedding_function=embedding_fn,
    configuration={"hnsw": {"space": "cosine"}},
)
collection.add(
    ids=["m1", "m2", "m3"],
    documents=[
        "Title: Space Song. Description: Phim ca nhạc ngoài không gian.",
        "Title: Office Life. Description: Phim hài về công sở.",
        "Title: Ocean Voices. Description: Ca sĩ khám phá đại dương.",
    ],
    metadatas=[
        {"type": "Movie", "release_year": 2022},
        {"type": "Movie", "release_year": 2019},
        {"type": "Movie", "release_year": 2023},
    ],
)
print(collection.count(), collection.peek())
```

Các danh sách phải khớp theo vị trí; ID cần duy nhất trong collection. Có thể tự cung cấp embedding thay vì dùng embedding function, nhưng query và corpus phải tương thích. Khi mở lại:

```python
collection = client.get_collection(
    name="movie_demo_v1", embedding_function=embedding_fn
)
```

Không giả định `get_or_create_collection` sẽ áp cấu hình mới vào collection cũ. Kiểm tra embedding function và metric thực tế, nhất là khi đổi version. Ví dụ chọn cosine rõ ràng; default index space trong tài liệu Chroma có thể là squared L2, nên không gọi mọi distance là cosine.

### 11.2. Query, filter và output shape

```python
result = collection.query(
    query_texts=["phim âm nhạc", "phim công sở"],
    n_results=2,
    where={
        "$and": [
            {"type": {"$eq": "Movie"}},
            {"release_year": {"$gt": 2020}},
        ]
    },
    include=["documents", "metadatas", "distances"],
)

for i, ids in enumerate(result["ids"]):
    print("Query", i, ids)
    print(result["documents"][i], result["distances"][i])
```

`query_texts` là danh sách; `ids[i][j]`, `documents[i][j]`, `metadatas[i][j]`, `distances[i][j]` mô tả hit `j` của query `i`. Hai query có tối đa `n_results` **mỗi query**, có thể ít hơn khi filter không đủ. Trường không được include có thể là `None`; embeddings thường cần yêu cầu riêng. Có thể dùng `query_embeddings` nếu tự tính vector tương thích.

`get(ids=[...])` lấy theo ID, không xếp hạng similarity và trả danh sách phẳng theo item; map theo ID nếu cần đối chiếu. Metadata filter hỗ trợ `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$and`, `$or`; kiểu dữ liệu phải phù hợp phép so sánh. Filter không thay thế authorization được enforce ở backend và tầng lưu trữ.

### 11.3. Update, upsert và delete

```python
collection.update(
    ids=["m1"],
    documents=["Title: Space Song. Description: Phim ca nhạc khoa học viễn tưởng."],
)
collection.upsert(
    ids=["m4"],
    documents=["Title: Music City. Description: Câu chuyện của các nhạc sĩ."],
    metadatas=[{"type": "Movie", "release_year": 2024}],
)
collection.delete(ids=["m4"])
```

`add` thêm item; `update` sửa item hiện có; `upsert` thêm hoặc cập nhật theo ID. Khi document đổi, bảo đảm vector được tính lại và đồng bộ. Metadata-only update thường không cần re-embed; kiểm tra semantics merge/replace theo version. `reset()` có thể xóa toàn bộ database và có thể cần cấu hình cho phép: **không dùng trên dữ liệu thật**. Các hàm `client.embed()`/`client.store()` trong một summary là pseudo-code, không phải API chuẩn ở ví dụ Chroma này.

## 12. Chi phí và vòng đời embedding

Ước lượng embedding cost: `tổng input tokens × đơn giá hiện hành/token`; dùng `tiktoken.encoding_for_model(...)` khi phù hợp và đối chiếu usage thực. Tính thêm query embedding, enrichment, overlap, re-embedding, storage/index, compute, retry, vận hành và generation/reranking nếu có. Giá trong slide là ví dụ lịch sử, không phải báo giá hiện tại.

Khi đổi model/version, dimension, preprocessing hoặc chunking có ảnh hưởng:

1. Version cấu hình, tạo index/collection mới; embed lại corpus và query bằng cấu hình tương thích.
2. Backfill, đối chiếu số record/dimension, source, ACL, xóa chunk cũ và kiểm thử chất lượng/chi phí.
3. So sánh offline hoặc dual-read, rollout có kiểm soát và chuẩn bị rollback.
4. Chỉ thu hồi index cũ sau khi đã xác minh và tuân thủ retention.

Không chỉ đổi embedding function trên collection đang chứa vector cũ. Dùng ID ổn định, upsert idempotent theo thiết kế, theo dõi lỗi và đảm bảo cập nhật/xóa tài liệu nguồn được phản ánh trong index.

## 13. Đánh giá từ model đến hệ thống

### 13.1. Metric theo tầng

| Tầng | Metric / kiểm thử | Ý nghĩa |
|---|---|---|
| Classification | Precision, recall, F1 từng lớp/macro, confusion matrix, calibration | Đo từng loại lỗi và imbalance |
| Summarization | ROUGE, coverage, factuality, human review | Overlap không đủ chứng minh trung thực |
| Extractive QA | Exact Match, token F1, no-answer/abstention, citation | Nhiều đáp án đúng có thể không khớp reference |
| Retrieval | Recall@k, Precision@k, MRR, NDCG@k với relevance labels | Đo tìm đúng nguồn và chất lượng thứ hạng |
| ANN | Recall so với exact top-k, latency, memory | Đo tổn thất do index xấp xỉ |
| RAG end-to-end | Answer correctness, groundedness, citation, abstention, task success | Nguồn đúng chưa chắc sinh đáp án đúng |
| Vận hành | p50/p95/p99 latency, throughput, lỗi, freshness, cost | Đo trong workload và dữ liệu thực |

- `Precision@k = số hit liên quan trong top-k / k`.
- `Recall@k = số tài liệu liên quan tìm được trong top-k / tổng số tài liệu liên quan trong ground truth` của query.
- MRR là trung bình nghịch đảo vị trí của kết quả liên quan đầu tiên; NDCG xét thứ hạng và có thể dùng relevance nhiều mức.
- Nêu rõ quy ước khi trả ít hơn `k`, ground truth không đầy đủ, hoặc một query có nhiều đáp án liên quan.

### 13.2. Quy trình debug retrieval kém

1. Kiểm tra nguồn đã parse đủ, OCR đúng, chunk và ACL không mất dữ liệu; xác nhận document đáng lẽ tìm được thực sự có trong index.
2. Kiểm tra mapping ID/vector, model, dimension, query/document encoding và metric; kiểm tra version index và freshness.
3. Tách lỗi **candidate không được retrieve** khỏi lỗi **candidate có nhưng xếp hạng thấp** và lỗi **LLM dùng sai context**.
4. Đo theo nhóm: tiếng Việt, mã chính xác, phủ định, câu hỏi dài/ngắn, domain, tenant, no-answer.
5. Thử từng thay đổi có kiểm soát: chunking/enrichment, embedding model, hybrid, top-k, ANN tuning, reranking; so cùng test set và theo dõi latency/cost.

## 14. Production, privacy và security

- **Quyền truy cập:** xác thực và xác định tenant/ACL trước retrieval; enforce ở backend và tầng lưu trữ phù hợp, không tin filter do client gửi hay prompt của LLM. Test truy cập chéo, xóa quyền và cập nhật ACL.
- **Dữ liệu:** chỉ gửi dữ liệu được phép tới provider; xem điều khoản retention/data residency, hạn chế PII và secret trong log/vector/metadata. Embedding không phải cơ chế ẩn danh được bảo đảm.
- **Prompt injection:** nội dung truy xuất là dữ liệu không đáng tin; không cho nội dung tài liệu ghi đè instructions, tự cấp quyền hoặc tự gọi tool. Áp dụng kiểm soát quyền và xác nhận bên ngoài model.
- **Reliability:** kiểm tra auth, rate limit, timeout, lỗi ingest và xóa; retry có giới hạn với lỗi tạm thời, đưa lỗi rõ ràng. Tránh trả kết quả “thành công” khi thiếu dữ liệu.
- **Observability:** theo dõi index coverage, stale chunks, drift, lỗi, chi phí và p95 latency; ghi model/config version, không log dữ liệu nhạy cảm không cần thiết.
- **Governance:** kiểm tra license model/dataset, pin version, benchmark trên ngôn ngữ/domain mục tiêu, chuẩn bị rollback và human review cho quyết định rủi ro cao.

## 15. System design: hỏi đáp tài liệu nội bộ

**Đề bài:** thiết kế hệ thống trả lời câu hỏi bằng tài liệu nội bộ, có phân quyền và dẫn nguồn.

### Bước 1 — Làm rõ yêu cầu

Số lượng/kích thước/định dạng tài liệu, ngôn ngữ, tốc độ cập nhật, số tenant, quyền theo document/chunk, query traffic, SLA, ngân sách, dữ liệu nhạy cảm, yêu cầu dẫn nguồn/no-answer và mức chấp nhận sai.

### Bước 2 — Ingestion

Nguồn có quyền sử dụng → parse PDF/OCR và kiểm tra chất lượng → chunk theo cấu trúc/token → gắn `source`, trang, `document_id`, `chunk_id`, version, ACL → embedding theo batch → upsert vào index. Đồng bộ cập nhật/xóa và kiểm tra index coverage. Không lưu key hay PII không cần thiết.

### Bước 3 — Query

Auth → xác định quyền từ backend → query embedding tương thích → retrieve trong phạm vi được phép, có thể hybrid → deduplicate/rerank → lấy context và nguồn → LLM trả lời dựa trên bằng chứng hoặc abstain → hiển thị citation. Không cho text trong tài liệu tự thay đổi quyền hay hành vi tool.

### Bước 4 — Đánh giá và vận hành

Tạo bộ query có relevance labels, no-answer và trường hợp khó; đo Recall@k/NDCG, ANN recall, groundedness/citation, correctness, p95, chi phí và leakage giữa tenant. Phân tích failure theo từng tầng, monitor freshness, có retry, versioning, migration/rollback và human review khi cần.

**Trade-off cần nêu:** chunk nhỏ/tăng overlap cải thiện một số truy vấn nhưng tăng vector/cost; hybrid/rerank có thể cải thiện exact match và thứ hạng nhưng thêm latency; self-host tăng kiểm soát nhưng tăng vận hành. Mọi lựa chọn phải đo trên dữ liệu và SLA thực.

## 16. Câu hỏi phỏng vấn và trả lời ngắn

1. **Hugging Face Hub khác Transformers thế nào?** Hub là nền tảng chia sẻ/khám phá tài nguyên; Transformers là thư viện làm việc với pretrained models.
2. **Chọn model dựa trên gì?** Task, ngôn ngữ, model card, license, hạn chế, context, tài nguyên; benchmark trên tập đại diện cùng latency/cost.
3. **Inference khác fine-tuning?** Inference dùng tham số hiện có; fine-tuning tiếp tục cập nhật tham số hoặc adapter.
4. **Pipeline làm gì?** Đóng gói preprocessing, model inference và postprocessing theo task; không thay thế đánh giá.
5. **Khi nào dùng Auto classes?** Khi cần kiểm soát tokenizer, tensor, model head, batching, logits, device hoặc threshold.
6. **Vì sao tokenizer phải khớp checkpoint?** Vì vocabulary, ID, special tokens và preprocessing phải tương thích với lúc model được train.
7. **`max_new_tokens` và `max_length`?** Trong text generation, cái đầu giới hạn token mới; cái sau thường tính tổng input + output.
8. **Zero-shot NLI có nghĩa model chưa train?** Không; model đã train, chỉ không cần huấn luyện riêng cho tập candidate labels khi inference.
9. **QNLI khác extractive QA?** QNLI phân loại quan hệ giữa câu hỏi và câu ứng viên; extractive QA tìm span trả lời trong context.
10. **Extractive khác abstractive summary?** Một bên chọn nội dung nguồn, một bên sinh diễn đạt mới; cả hai đều có thể sai ý hoặc thiếu thông tin.
11. **PDF QA cần gì ngoài model?** Parse/OCR, chunk, nguồn/trang, retrieval, test no-answer, quyền truy cập và kiểm chứng citation.
12. **Embedding là gì?** Vector model học được để biểu diễn input trong không gian hữu ích cho một số quan hệ; không bảo đảm hiểu đúng.
13. **Embedding bao nhiêu chiều?** Tùy model và cấu hình; `text-embedding-3-small` mặc định 1.536, `large` 3.072 trong ví dụ.
14. **Tại sao không trộn vector từ hai model cùng dimension?** Dimension bằng nhau không bảo đảm các trục và hình học cùng không gian.
15. **Cosine similarity khác distance?** Với định nghĩa `distance = 1 - similarity`, similarity cao hơn gần hơn, distance thấp hơn gần hơn.
16. **Khi nào cosine, dot product và L2 cho cùng ranking?** Khi cả query và corpus đều unit-normalized; score và threshold vẫn khác.
17. **Semantic khác keyword search?** Semantic tìm quan hệ/paraphrase; keyword mạnh ở exact match. Hybrid có thể kết hợp, phải benchmark.
18. **Enriched embedding có lợi gì?** Thêm title/topic/keywords có thể làm rõ nội dung nhưng tăng token, nhiễu và nguy cơ leakage.
19. **Recommendation dùng lịch sử thế nào?** Mean/weighted mean hoặc query từng item rồi gộp; loại item đã xem, đo diversity và cold-start.
20. **Classification bằng embedding hoạt động thế nào?** Embed input và mô tả nhãn, chọn nhãn gần; thêm unknown/threshold và đánh giá bằng nhãn thật.
21. **Vector DB có bắt buộc?** Không; exact scan hoặc index trong DB hiện có có thể đủ. Chọn theo quy mô, latency, filter và vận hành.
22. **ANN đánh đổi gì?** Giảm latency thường đổi bằng recall và chi phí index; đo ANN recall so với exact cùng metric/filter.
23. **`query` và `get` trong Chroma khác nhau?** `query` xếp hạng theo vector, output lồng theo query; `get` lấy record không xếp hạng, output phẳng.
24. **`add`, `update`, `upsert` khác nhau?** Thêm record, sửa record hiện có, hoặc thêm/sửa theo ID tương ứng.
25. **Làm gì khi đổi embedding model?** Version, tạo index mới, re-embed corpus/query, backfill, đánh giá, rollout và rollback.
26. **Vì sao score cao không bảo đảm câu trả lời đúng?** Score chỉ đo tín hiệu model/metric, không chứng minh nguồn đúng, đủ mới hay generation grounded.
27. **Dùng t-SNE để chứng minh model tốt được không?** Không; chỉ hỗ trợ khám phá trực quan, cần evaluation định lượng trên tác vụ thật.
28. **Ngăn lộ dữ liệu giữa tenant thế nào?** Enforce quyền tại backend và tầng lưu trữ, kiểm tra ACL khi retrieve, test truy cập chéo; không dựa vào prompt.

## 17. Bài tập tự luyện

1. **Toán:** Với `a=[1,0]`, `b=[0,1]`, cosine similarity bằng 0 và cosine distance bằng 1. Với `c=[1,0]`, similarity giữa `a,c` bằng 1 và distance bằng 0. Giải thích chiều sắp xếp trước khi chọn top-1.
2. **Thiết kế classification:** Có 4 nhãn support nhưng 20% ticket ngoài phạm vi. Đề xuất NLI hoặc embedding-label baseline, tạo validation gồm unknown, chọn threshold theo chi phí bỏ sót và sai tuyến, báo confusion matrix và tỷ lệ abstain.
3. **Debug retrieval:** Document có trong database nhưng query không tìm thấy. Kiểm tra parse/chunk, ACL/filter, mapping và embedding version, metric, exact search so với ANN, sau đó thử hybrid/rerank và đo lại.
4. **Ước tính bộ nhớ:** 1 triệu vector × 1.536 × 4 byte = 6.144.000.000 byte; giải thích vì sao dung lượng triển khai sẽ lớn hơn con số raw.
5. **QA không có đáp án:** Tạo câu hỏi ngoài tài liệu, đánh giá tỷ lệ model vẫn trả lời, thiết kế abstain/citation và chuyển người review theo mức rủi ro.

## 18. Checklist trước phỏng vấn

- [ ] Phân biệt Hub, Transformers, Datasets, Spaces và Inference Providers; biết đọc model/dataset card.
- [ ] Giải thích pipeline, Auto classes, tokenizer, attention mask, padding/truncation và model head.
- [ ] Phân biệt sentiment, QNLI, zero-shot, extractive/abstractive summary và extractive/generative QA.
- [ ] Viết được request embedding đơn/batch; hiểu input index, token, dimension và tương thích model.
- [ ] Tính cosine similarity/distance, giải thích normalization, metric và threshold.
- [ ] Thiết kế semantic/hybrid search, enrichment, chunking, recommendation và zero-shot classification.
- [ ] Giải thích exact vs ANN/HNSW, memory ước lượng, recall và trade-off.
- [ ] Hiểu Chroma collection, `add`, `query`, `get`, `update`, `upsert`, `delete`, multiple queries và filter.
- [ ] Nêu evaluation theo tầng, privacy/ACL, prompt injection, versioning, cost và rollback.
- [ ] Trình bày system design từ ingestion đến trả lời có nguồn và no-answer.

## 19. Nguồn tham khảo

### Nguồn trong thư mục

- [Tổng hợp Working with Hugging Face](./1.Working%20with%20Hugging%20Face/output.md) — bảy bài: Hub, inference, Datasets, classification, summarization, Auto models/tokenizers, Document Q&A.
- [Tổng hợp Introduction to Embeddings with the OpenAI API](./2.Introduction%20to%20Embeddings%20with%20the%20OpenAI%20API/output.md) — mười bài: embeddings, vector space, text similarity, semantic search/enrichment, recommendation, classification và bốn bài vector DB/Chroma.
- [Getting Started with Hugging Face](./1.Working%20with%20Hugging%20Face/1.%20Getting%20Started%20with%20Hugging%20Face/) · [Building Pipelines with Hugging Face](./1.Working%20with%20Hugging%20Face/2.Building%20Pipelines%20with%20Hugging%20Face/)
- [What are Embeddings?](./2.Introduction%20to%20Embeddings%20with%20the%20OpenAI%20API/1.What%20are%20Embeddings%3F/) · [Embeddings for AI Applications](./2.Introduction%20to%20Embeddings%20with%20the%20OpenAI%20API/2.Embeddings%20for%20AI%20Applications/) · [Vector Databases](./2.Introduction%20to%20Embeddings%20with%20the%20OpenAI%20API/3.%20Vector%20Databases/)

### Tài liệu chính thức

- [Hugging Face Hub](https://huggingface.co/docs/hub/index) · [Transformers](https://huggingface.co/docs/transformers/index) · [Datasets](https://huggingface.co/docs/datasets/index) · [Inference Providers](https://huggingface.co/docs/inference-providers/en/index)
- [OpenAI Embeddings guide](https://platform.openai.com/docs/guides/embeddings) · [Embeddings API](https://platform.openai.com/docs/api-reference/embeddings) · [API pricing](https://openai.com/api/pricing/)
- [Chroma collection configuration](https://docs.trychroma.com/docs/collections/configure) · [Chroma query and get](https://docs.trychroma.com/docs/querying-collections/query-and-get)
- [scikit-learn t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
