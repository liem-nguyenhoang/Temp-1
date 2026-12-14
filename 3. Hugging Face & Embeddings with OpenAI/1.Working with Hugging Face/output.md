# Hugging Face cho AI Engineer: kiến thức cốt lõi và ôn phỏng vấn

> **Phạm vi:** tổng hợp toàn bộ nội dung trong `1.Working with Hugging Face`: Hugging Face Hub, chạy model, Datasets, text classification, summarization, Auto classes, tokenizer và hỏi đáp trên tài liệu. Các ghi chú về production, đánh giá và phỏng vấn là phần mở rộng để vận dụng, không phải toàn bộ đều được giảng trong khóa học.
>
> Các model được nêu là ví dụ, không phải khuyến nghị mặc định cho mọi ngôn ngữ hoặc môi trường. Kiểm tra model card, giấy phép, tính khả dụng và tài liệu API trước khi sử dụng.

## Mục lục

1. [Bức tranh tổng quan](#1-bức-tranh-tổng-quan)
2. [Hugging Face Hub và cách chọn model](#2-hugging-face-hub-và-cách-chọn-model)
3. [Inference: local và Inference Providers](#3-inference-local-và-inference-providers)
4. [Hugging Face Datasets](#4-hugging-face-datasets)
5. [Text classification](#5-text-classification)
6. [Text summarization](#6-text-summarization)
7. [Auto models và tokenizers](#7-auto-models-và-tokenizers)
8. [Document question answering](#8-document-question-answering)
9. [Đánh giá và triển khai thực tế](#9-đánh-giá-và-triển-khai-thực-tế)
10. [Câu hỏi phỏng vấn](#10-câu-hỏi-phỏng-vấn)
11. [Checklist ôn tập nhanh](#11-checklist-ôn-tập-nhanh)
12. [Nguồn học](#12-nguồn-học)

---

## 1. Bức tranh tổng quan

**Hugging Face** là hệ sinh thái và cộng đồng để khám phá, chia sẻ và sử dụng model, dataset và ứng dụng AI. Nó không chỉ là một model hay một API.

| Thành phần | Vai trò | Ví dụ |
|---|---|---|
| **Hub** | Nơi lưu trữ, khám phá, cộng tác và chia sẻ model, dataset, ứng dụng | Chọn model theo task, ngôn ngữ, license |
| **Models** | Repository chứa weights, cấu hình, tokenizer và/hoặc tài liệu model | Model sentiment, text generation, QA |
| **Datasets** | Dataset repository, dataset card và công cụ xem dữ liệu | Dữ liệu văn bản để huấn luyện hoặc đánh giá |
| **Spaces** | Lưu trữ/chia sẻ ứng dụng hoặc demo AI | Demo tương tác cho model |
| **Transformers** | Thư viện làm việc với pretrained models, cho inference và training | `pipeline`, `AutoTokenizer`, `AutoModel...` |
| **Datasets library** | Tải, xử lý và chia sẻ dataset trong Python | `load_dataset`, `filter`, `select` |
| **Inference Providers** | Truy cập inference từ xa thông qua nhà cung cấp | Gọi chat model thay vì tự chạy GPU |

### Các khái niệm cần phân biệt

- **Pretraining:** học biểu diễn hoặc dự đoán trên lượng dữ liệu lớn trước khi áp dụng vào task cụ thể.
- **Fine-tuning:** tiếp tục huấn luyện model pretrained trên dữ liệu/task mục tiêu; không đồng nghĩa với inference.
- **Inference:** dùng model đã có để dự đoán, ví dụ phân loại sentiment hoặc sinh token tiếp theo.
- **Pipeline:** lớp trừu tượng đóng gói các bước preprocessing → model inference → postprocessing; khác với việc tự điều khiển từng bước qua Auto classes.
- **Token:** đơn vị mà tokenizer/model xử lý, không nhất thiết là một từ hay một ký tự. Số token tùy ngôn ngữ và tokenizer.
- **Model ID:** thường có dạng `organization-or-user/model-name`; repository ID không tự đảm bảo chất lượng, khả năng tương thích hay license.

---

## 2. Hugging Face Hub và cách chọn model

### 2.1. Quy trình lựa chọn

Ví dụ: tìm model sinh văn bản để xây chatbot nội bộ:

1. Xác định **task**, modality, ngôn ngữ, dữ liệu và yêu cầu về đầu ra; trên Hub chọn bộ lọc **Text Generation**.
2. Lọc và lập shortlist theo license, ngôn ngữ, kích thước, định dạng, framework và khả năng triển khai.
3. Đọc **model card**, không chỉ dựa vào số lượt tải hay mức trending.
4. Xác nhận model thực sự phù hợp với mục tiêu: base model hay instruction/chat model, cửa sổ ngữ cảnh, tokenizer và cách prompt/chat template.
5. Tạo tập đánh giá đại diện dữ liệu thực tế; đo chất lượng, latency và tài nguyên trước khi chọn.
6. Nếu cần fine-tune trên dữ liệu nội bộ, kiểm tra quyền sử dụng dữ liệu, license và rủi ro rò rỉ; đánh giá trước/sau fine-tuning trên cùng tập test độc lập.

### 2.2. Đọc model card

| Thông tin | Câu hỏi cần trả lời |
|---|---|
| Chủ sở hữu, model ID, revision | Ai cung cấp? Có thể cố định revision để tái lập kết quả không? |
| Task và modality | Model được thiết kế cho classification, generation, QA, ảnh hay audio? |
| Ngôn ngữ, domain | Có phù hợp tiếng Việt và domain của ứng dụng không? |
| Intended use và limitations | Dùng được cho mục đích nào? Các trường hợp ngoài phạm vi? |
| Training data và phương pháp | Có phù hợp dữ liệu mục tiêu, rủi ro bias hoặc leakage không? |
| Evaluation | Benchmark, dữ liệu đánh giá và metric là gì? Có so sánh công bằng không? |
| License và điều kiện truy cập | Có được dùng thương mại, phân phối hoặc sửa đổi không? Có yêu cầu chấp thuận không? |
| Kích thước, context, yêu cầu phần cứng | Có chạy được với RAM/VRAM, latency và chi phí hiện có không? |

Không phải model card nào cũng đầy đủ hoặc chính xác tuyệt đối. Thiếu thông tin là một rủi ro cần điều tra, không phải bằng chứng model an toàn.

Hub còn có tùy chọn xem ví dụ sử dụng Transformers hoặc các công cụ serving như **vLLM**. vLLM hữu ích khi phục vụ LLM với throughput/quản lý bộ nhớ hiệu quả, nhưng hiệu quả thực tế phụ thuộc model, tải và phần cứng.

---

## 3. Inference: local và Inference Providers

### 3.1. So sánh

| Tiêu chí | Local / tự triển khai | Inference Providers |
|---|---|---|
| Compute | Chạy trên máy, server hoặc môi trường cloud do mình quản lý | Nhà cung cấp chạy model từ xa |
| Tài nguyên | Cần đủ RAM/VRAM; model lớn có thể chậm trên CPU | Không cần tự quản GPU cho mỗi request |
| Chi phí | Không nhất thiết miễn phí: phần cứng, điện, vận hành, cloud | Phụ thuộc provider, model, usage và chính sách hiện hành |
| Dữ liệu | Có thể giữ trong hạ tầng kiểm soát được nếu cấu hình đúng | Input/output có thể rời hạ tầng; kiểm tra chính sách dữ liệu |
| Vận hành | Chủ động version, scaling, giám sát, bảo mật | Ít quản lý hạ tầng hơn nhưng phụ thuộc provider/network |
| Phù hợp | Yêu cầu kiểm soát cao hoặc workload ổn định | Thử nghiệm nhanh, model lớn, tải biến động |

**Local không nhất thiết là laptop:** một server/cloud VM tự quản cũng có thể chạy inference local trong môi trường đó. GPU hữu ích cho nhiều model lớn nhưng không phải mọi model đều bắt buộc GPU. Không giả định credit miễn phí hoặc một model luôn sẵn trên mọi provider.

### 3.2. Local text generation với `pipeline`

Cài môi trường phù hợp: `pip install transformers torch` (lần chạy đầu thường cần tải model). Chọn phiên bản tương thích và cố định dependency/revision cho môi trường production.

```python
from transformers import pipeline

generator = pipeline(
    task="text-generation",
    model="openai-community/gpt2",
    device=-1,  # CPU; dùng GPU với cấu hình và PyTorch phù hợp
)

results = generator(
    "What if AI",
    max_new_tokens=20,
    do_sample=True,
    num_return_sequences=2,
)

for item in results:
    print(item["generated_text"])
```

- `max_new_tokens` giới hạn **số token mới**, không bao gồm prompt; `max_length` thường giới hạn tổng độ dài prompt + output. Tránh nhầm hai tham số.
- `num_return_sequences=2` trả về hai chuỗi; bật sampling ở ví dụ này để có thể tạo các kết quả khác nhau. Output sinh không được bảo đảm giống nhau giữa các lần chạy.
- `generated_text` thường bao gồm prompt với text-generation pipeline; có thể cấu hình `return_full_text=False` nếu chỉ cần phần sinh thêm.
- GPT-2 ở đây chỉ minh họa text completion, không mặc nhiên là một instruction/chat model hoặc phù hợp production.

### 3.3. Inference từ xa

Ví dụ theo API `huggingface_hub` trong slide. Đặt `HF_TOKEN` bằng cơ chế quản lý secret của môi trường; không đưa token vào source code.

```python
import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="together",
    api_key=os.environ["HF_TOKEN"],
)

response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V3",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(response.choices[0].message.content)
```

`messages` gồm role và content; đầu ra được đọc qua `choices[0].message.content`. Provider, model ID, quyền truy cập, billing và chữ ký API có thể thay đổi: tra [Inference Providers](https://huggingface.co/docs/inference-providers/en/index). Trong ứng dụng thực tế cần xử lý timeout, rate limit, lỗi auth/provider và retry có giới hạn; không in secret hoặc dữ liệu nhạy cảm vào log.

---

## 4. Hugging Face Datasets

### 4.1. Tìm và thẩm định dataset

Trên Hub, lọc theo modality, task, ngôn ngữ và từ khóa. Ví dụ khóa học: tìm dữ liệu text generation tiếng Ý để fine-tune. Đọc **dataset card** và xem trước dữ liệu bằng Dataset Viewer/Data Studio nếu có; một số giao diện hỗ trợ truy vấn SQL như `WHERE ... LIKE ...`.

Trước khi chọn cần kiểm tra:

- Nguồn gốc, cách thu thập/gán nhãn, giấy phép và quyền sử dụng.
- Số lượng, schema, ngôn ngữ, domain, phân phối nhãn, chất lượng và bias.
- Split thực tế có sẵn: `train`, `validation`, `test` hoặc tên khác; không giả định mọi dataset có đủ.
- Dữ liệu cá nhân, trùng lặp, contamination/leakage giữa các split.

**Train** dùng học tham số; **validation** dùng chọn model/hyperparameter/ngưỡng; **test** dành cho đánh giá cuối cùng. Không dùng test để lặp đi lặp lại điều chỉnh model.

### 4.2. Tải, lọc, chọn hàng

```python
from datasets import load_dataset

data = load_dataset("IVN-RIN/BioBERT_Italian", split="train")
print(data.column_names)

# Substring có dấu cách, gần với ví dụ trong slide; có phân biệt hoa/thường.
filtered = data.filter(lambda row: " bella " in row["text"])
first_two = filtered.select(range(min(2, len(filtered))))

if len(first_two) > 0:
    print(first_two[0]["text"])
```

- `load_dataset(...)` không có `split` thường trả `DatasetDict` chứa các split; có `split` thường trả một `Dataset`.
- `filter` giữ các hàng thỏa điều kiện; `select` chọn theo chỉ số và thứ tự chỉ định. Điều kiện substring đơn giản không tương đương word matching ngôn ngữ tự nhiên.
- Các `Dataset` thông thường dùng Apache Arrow, định dạng cột thuận tiện cho truy cập và xử lý dữ liệu. Trường hợp streaming là `IterableDataset` và có các giới hạn thao tác khác; không mặc định áp dụng `len`/`select` như ví dụ.
- Tên cột/split, cách tải và khả năng truy cập phụ thuộc dataset và phiên bản thư viện; phải kiểm tra dataset card.

---

## 5. Text classification

**Text classification** gán một hoặc nhiều nhãn cho văn bản. Pipeline thường trả `label` và `score`; phải hiểu các nhãn và cách tính score theo model/task.

### 5.1. Các task trong khóa học

| Task | Input | Output/ý nghĩa | Ứng dụng |
|---|---|---|---|
| Sentiment | Một câu/đoạn | Positive/negative, hoặc tập nhãn khác | Phân tích review, mạng xã hội |
| Grammatical acceptability | Một câu | Acceptable/unacceptable | Công cụ học ngôn ngữ; không tự sửa lỗi |
| QNLI | Cặp câu hỏi và câu/passage ứng viên | Entailment/not entailment: câu ứng viên có hỗ trợ trả lời câu hỏi không | Lọc đoạn cho QA, đánh giá quan hệ câu |
| Zero-shot classification | Văn bản + danh sách candidate labels | Nhãn và score theo nội dung | Định tuyến sales/marketing/support |

Ví dụ QNLI: “What state is Hollywood in?” + “Hollywood is in California” hỗ trợ trả lời; “Hollywood is known for its movies” không trả lời câu hỏi đó. QNLI là bài toán **phân loại quan hệ**, không trực tiếp trích xuất câu trả lời. Tên `LABEL_0`/`LABEL_1` không có ý nghĩa chung cho mọi model: kiểm tra `model.config.id2label`, model card và cách model được huấn luyện. Khi input gồm hai chuỗi, bảo đảm định dạng cặp và thứ tự theo tài liệu model; ghép bằng dấu phẩy không mặc nhiên tương đương tokenization theo cặp.

### 5.2. Sentiment với pipeline

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)

result = classifier("I dislike pineapple on pizza")
print(result[0]["label"], result[0]["score"])
```

Model này được fine-tune cho sentiment tiếng Anh SST-2; không nên mặc định chất lượng tốt cho tiếng Việt, sarcasm, domain y tế hoặc tập nhãn khác.

### 5.3. Zero-shot classification

Zero-shot cho phép đưa candidate labels khi inference mà không cần train riêng cho chính tập nhãn đó. Nhiều model triển khai bằng **NLI**: biến label thành hypothesis rồi đánh giá quan hệ với input. Điều này không có nghĩa model chưa từng học ngôn ngữ hay bài toán liên quan.

```python
from transformers import pipeline

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
)
result = classifier(
    "We would like to feature your courses in our newsletter.",
    candidate_labels=["marketing", "sales", "support"],
    multi_label=False,
)
print(result["labels"][0], result["scores"][0])
```

- `multi_label=False`: các candidate labels được so sánh như những lựa chọn cạnh tranh. `multi_label=True`: đánh giá từng nhãn độc lập; nhiều nhãn có thể cùng phù hợp. Chi tiết chuẩn hóa phụ thuộc pipeline.
- Kết quả phụ thuộc cách đặt tên nhãn, tập candidate và hypothesis template. Model trong slide có thể dự đoán “support” cho ví dụ newsletter; score cao không chứng minh nhãn đúng.
- Score là output của model/pipeline, **không mặc nhiên là xác suất đã calibration**. Chọn threshold trên validation set phù hợp chi phí false positive/false negative.
- Thách thức: đa nghĩa, mỉa mai, ngôn ngữ/domain khác, nhãn mất cân bằng, văn bản dài hoặc thiếu ngữ cảnh.

---

## 6. Text summarization

Tóm tắt rút ngắn văn bản trong khi giữ thông tin quan trọng.

| | Extractive | Abstractive |
|---|---|---|
| Cách làm | Chọn các câu/đoạn từ văn bản gốc | Sinh văn bản mới, có thể diễn đạt lại |
| Ưu điểm | Dễ truy vết về nguồn; thường giữ nguyên câu chữ | Linh hoạt, cô đọng và mạch lạc hơn |
| Hạn chế | Có thể rời rạc, dài, mất mạch | Có nguy cơ hallucination/sai số |
| Ví dụ | Trích điều khoản pháp lý, câu quan trọng trong báo cáo | Tóm tắt tin tức, mô tả nội dung |

Trích nguyên văn **không bảo đảm đúng ý**: bỏ ngữ cảnh, phủ định, điều kiện hoặc mốc thời gian vẫn có thể làm sai. Chi phí cũng phụ thuộc thuật toán và model; extractive không phải lúc nào cũng rẻ hơn.

### Ví dụ abstractive

```python
from transformers import pipeline

summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
)
article = (
    "A company introduced a four-day workweek trial across three teams. "
    "After six months, employee satisfaction improved, while management "
    "reported that delivery times stayed broadly unchanged. "
    "The company plans to review the trial before expanding it."
)
result = summarizer(article, min_new_tokens=10, max_new_tokens=40)
print(result[0]["summary_text"])
```

- `min_new_tokens` và `max_new_tokens` điều khiển số token **sinh mới**, không phải số từ; chọn giới hạn phù hợp input/model.
- Ví dụ slide gọi model `nyamuda/extractive-summarization` qua pipeline `summarization`, còn summary dùng `extractive-model` làm placeholder. **Không suy ra mọi model extractive đều tương thích pipeline sinh văn bản này**, và `extractive-model` không phải model ID chạy được. Cần kiểm tra model card; các phương pháp sentence ranking/selection có thể cần pipeline hay code riêng.
- Văn bản vượt context window cần chia đoạn theo token và xử lý gộp/tóm tắt nhiều tầng; lưu ý thông tin xuyên đoạn và kiểm chứng tóm tắt cuối.
- Đánh giá: độ bao phủ, tính trung thực với nguồn, tính mạch lạc, độ dài; ROUGE hữu ích để so overlap với reference nhưng không đủ chứng minh factuality. Với lĩnh vực quan trọng cần review của con người và kiểm tra nguồn.

---

## 7. Auto models và tokenizers

### 7.1. Pipeline so với Auto classes

| | `pipeline` | `AutoTokenizer` + `AutoModel...` |
|---|---|---|
| Mức trừu tượng | Cao, nhanh tạo baseline | Thấp hơn, chủ động từng bước |
| Pre/postprocessing | Pipeline đảm nhận theo task | Tự xử lý input, logits, score, threshold |
| Điều khiển | Có thể cấu hình model, tokenizer và một số tham số | Dễ kiểm soát batching, tensor, device, model head |
| Hạn chế | Không phù hợp mọi workflow tùy biến | Nhiều code hơn; dễ mắc lỗi xử lý tensor/nhãn |

Auto classes chọn implementation tương ứng với cấu hình checkpoint:

- `AutoTokenizer`: tải tokenizer tương thích.
- `AutoModel`: base model, thường trả hidden states; không mặc định trả nhãn cho task.
- `AutoModelForSequenceClassification`: có classification head.
- Các head khác, ví dụ `AutoModelForQuestionAnswering`, `AutoModelForCausalLM` hoặc `AutoModelForSeq2SeqLM`, phục vụ task tương ứng. Chọn đúng checkpoint **đã train/fine-tune cho task**, không chỉ đúng tên class.

### 7.2. Tokenizer làm gì?

Tokenizer chuyển text thành token và ID theo vocabulary cùng quy tắc của model; có thể normalization, thêm special tokens, padding và truncation. Quy tắc normalization như lowercase hay bỏ dấu **phụ thuộc tokenizer**, không áp dụng cho tất cả.

Ví dụ `.tokenize()` cho biết các token dạng chuỗi; muốn đưa vào model cần gọi tokenizer để nhận `input_ids`, `attention_mask` và các trường tương ứng. WordPiece có thể hiển thị subword bắt đầu bằng `##`, nhưng không phải tokenizer nào cũng dùng quy ước đó.

Luôn dùng tokenizer đi kèm checkpoint/revision hoặc tokenizer tương thích được tài liệu model chỉ rõ. Sai vocabulary, special tokens, thứ tự input hoặc normalization có thể làm chất lượng giảm dù code vẫn chạy.

### 7.3. Tự thực hiện classification

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
model.eval()

inputs = tokenizer(
    ["I dislike pineapple on pizza", "This is a great course"],
    padding=True,
    truncation=True,
    return_tensors="pt",
)
with torch.inference_mode():
    logits = model(**inputs).logits
    probabilities = torch.softmax(logits, dim=-1)

for row in probabilities:
    index = row.argmax().item()
    print(model.config.id2label[index], row[index].item())
```

- `padding=True` tạo batch cùng độ dài; `attention_mask` cho model biết phần nào cần chú ý. `truncation=True` có thể làm mất thông tin: đặt chiến lược xử lý input dài rõ ràng.
- `model.eval()` đưa model vào chế độ inference; `torch.inference_mode()` tránh theo dõi gradient. Chúng không tự động hiệu chỉnh confidence.
- Ví dụ dùng softmax vì đây là single-label classification. Với multi-label, thường cần sigmoid và threshold riêng theo cách huấn luyện; không dùng softmax một cách máy móc.
- Nếu dùng GPU, chuyển model **và tất cả tensor input** đến cùng device.

Cũng có thể kết hợp Auto classes với pipeline:

```python
from transformers import pipeline

custom_pipeline = pipeline(
    task="text-classification",
    model=model,
    tokenizer=tokenizer,
)
print(custom_pipeline("The course is useful."))
```

Truy cập model trực tiếp hữu ích cho custom threshold, batching, preprocessing hoặc workflow nhiều giai đoạn; threshold cần được chọn/đánh giá trên tập validation đại diện.

---

## 8. Document question answering

### 8.1. Bài toán và phân biệt các cách QA

Đầu vào gồm **câu hỏi** và **tài liệu/context**; mục tiêu là đưa ra câu trả lời có căn cứ. Các ví dụ: tìm điều khoản hợp đồng, số liệu báo cáo, câu trả lời trong tài liệu hỗ trợ hoặc chính sách HR.

- **Extractive QA:** dự đoán vị trí bắt đầu/kết thúc của một span trong context; câu trả lời là đoạn trích, không phải câu tự do.
- **Generative QA:** sinh câu trả lời, có thể diễn đạt lại/tổng hợp nhưng cũng có thể bịa.
- **Retrieval + QA/RAG:** tìm các đoạn liên quan trước, sau đó extract hoặc generate dựa trên chúng. Retrieval không tự bảo đảm câu trả lời đúng.
- `pipeline("question-answering")` trong ví dụ dùng **text** đã trích xuất, không trực tiếp hiểu layout của PDF. Trong Transformers, task `document-question-answering` có thể chỉ một pipeline khác cho document image/layout tùy model; không nhầm tên bài toán chung với tên API cụ thể.

### 8.2. Đọc PDF và extractive QA theo từng trang

Cài `pypdf`, `transformers`, `torch`. Ví dụ dùng đúng checkpoint đã fine-tune QA trong slide, thay vì base model chung chung.

```python
from pathlib import Path
from pypdf import PdfReader
from transformers import pipeline

pdf_path = Path("US-Employee_Policy.pdf")
reader = PdfReader(str(pdf_path))
pages = []
for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()
    if text and text.strip():
        pages.append((page_number, text))

if not pages:
    raise ValueError("PDF không có text trích xuất được; kiểm tra file hoặc dùng OCR.")

qa = pipeline(
    "question-answering",
    model="distilbert/distilbert-base-cased-distilled-squad",
)
question = "How many volunteer days are offered annually?"
answers = []
for page_number, context in pages:
    answer = qa(question=question, context=context)
    answers.append((page_number, answer))

page_number, best = max(answers, key=lambda item: item[1]["score"])
print(f"Trang: {page_number}; trích đoạn ứng viên: {best['answer']}")
print(f"Điểm model: {best['score']:.4f}")
```

File PDF trong code là ví dụ đầu vào, không có sẵn mặc định. Kết quả “1 ngày” trong bài học chỉ đúng với tài liệu cụ thể được dùng ở đó, không phải mặc định cho mọi chính sách.

**Giới hạn quan trọng:**

1. `extract_text()` có thể trả `None` hoặc không giữ tốt bảng, thứ tự đọc và layout. PDF scan cần OCR; cần kiểm tra và xử lý trang trích xuất thất bại thay vì ngầm coi là hoàn chỉnh.
2. Model SQuAD trong ví dụ là extractive QA tiếng Anh, không mặc định phù hợp tiếng Việt hoặc domain HR. Checkpoint này không được bảo đảm trả lời “không biết”; nếu không có đáp án trong context, model vẫn có thể chọn một span.
3. Điểm `score` không tự chứng minh đúng hay so sánh ổn định giữa mọi đoạn; không đưa câu trả lời có điểm cao nhất ra như một sự thật được xác nhận. Cần đánh giá khả năng abstain/no-answer, threshold trên dữ liệu có nhãn, hiển thị trích dẫn và xác minh thủ công khi cần.
4. Trang dài có thể vượt giới hạn context; pipeline có thể dùng cửa sổ token tùy cấu hình/phiên bản. Phải kiểm thử cấu hình và độ bao phủ, không giả định toàn bộ tài liệu được xem cùng lúc. Câu trả lời cần thông tin xuyên trang có thể bị bỏ sót trong cách xử lý theo trang.
5. Với tài liệu dài, tách chunk theo token, giữ metadata nguồn/trang và overlap hợp lý; truy xuất top-k đoạn, rerank nếu cần, rồi QA trên context được chọn. Đánh giá riêng retrieval và answer, đặc biệt tình huống không có câu trả lời.
6. Đối với HR/pháp lý/tài chính cần phân quyền, bảo vệ PII, kiểm soát version tài liệu và có quy trình con người xác nhận; câu trả lời phải dẫn được nguồn.

---

## 9. Đánh giá và triển khai thực tế

### 9.1. Chọn metric theo task

| Task | Đánh giá gợi ý | Điểm cần lưu ý |
|---|---|---|
| Classification | Precision, recall, F1 theo lớp; confusion matrix; accuracy nếu phù hợp | Macro-F1 cho cái nhìn giữa các lớp, chú ý imbalance và calibration |
| Zero-shot routing | F1 theo nhãn, tỷ lệ abstain, review lỗi thực tế | Thử label wording, tập nhãn, threshold và dữ liệu mới |
| Summarization | ROUGE so với reference; đánh giá factuality, coverage và review | ROUGE không đo đầy đủ tính đúng/đủ |
| Extractive QA | Exact Match, token F1 so với nhãn; no-answer và dẫn nguồn | Nhiều cách diễn đạt đúng có thể không khớp reference |
| Retrieval | Recall@k, MRR hoặc metric phù hợp | Retriever tốt chưa đảm bảo generator/QA đúng |
| Production | Latency p50/p95, throughput, lỗi, chi phí, mức sử dụng bộ nhớ | Đo trên workload và phần cứng thực tế |

Tạo test set độc lập theo domain/ngôn ngữ, gồm trường hợp dài, mơ hồ, mỉa mai, không có đáp án và dữ liệu nhạy cảm đã được xử lý phù hợp. Đánh giá riêng các nhóm quan trọng, thay vì chỉ dựa vào metric trung bình.

### 9.2. Checklist production

1. **Governance:** kiểm tra license model/dataset, quyền dữ liệu, chính sách provider và khả năng audit.
2. **Reproducibility:** pin revision model/tokenizer và version dependencies; ghi lại cấu hình, metric và nguồn dữ liệu đánh giá.
3. **Security/privacy:** lưu secret an toàn; tránh đưa PII vào log; kiểm soát ai được truy cập model, dữ liệu và output.
4. **Reliability:** xử lý lỗi download, auth, timeout, rate limit; retry có giới hạn; hiển thị lỗi thay vì giả vờ thành công.
5. **Performance:** thử batch size, CPU/GPU, độ dài input và độ đồng thời; cân bằng latency, throughput và chi phí.
6. **Observability:** theo dõi chất lượng, drift, lỗi và độ trễ theo thời gian; xây cơ chế rollback và human review phù hợp.
7. **Responsible AI:** kiểm tra bias, hạn chế model, hallucination và độ an toàn trong bối cảnh sử dụng.

---

## 10. Câu hỏi phỏng vấn

### Cơ bản

**1. Hugging Face Hub khác Transformers thế nào?**  
Hub là nền tảng/repository để khám phá và chia sẻ model, dataset, ứng dụng; Transformers là thư viện Python để tải và làm việc với pretrained models. Có thể dùng thư viện khác với tài nguyên trên Hub.

**2. Chọn model dựa trên những gì?**  
Task, ngôn ngữ/domain, license, model card, dữ liệu/benchmark, giới hạn context, khả năng chạy, latency và chi phí. Sau đó benchmark trên dữ liệu riêng và kiểm tra failure cases.

**3. Inference khác fine-tuning ra sao?**  
Inference dùng tham số hiện có để dự đoán; fine-tuning cập nhật tham số hoặc adapter bằng dữ liệu huấn luyện. Không cần fine-tune để chạy inference.

**4. Local hay provider tốt hơn?**  
Không có đáp án tuyệt đối. So sánh quyền kiểm soát dữ liệu, độ trễ, GPU, scale, chi phí vận hành và phụ thuộc nhà cung cấp; xác nhận bằng benchmark và yêu cầu bảo mật.

**5. `pipeline` thực hiện những gì?**  
Thông thường: nhận input → tokenizer/processor → model → xử lý output theo task. Nó giúp tạo baseline nhanh nhưng không loại bỏ nhu cầu kiểm tra model, tiền xử lý và đánh giá.

**6. `max_length` khác `max_new_tokens` thế nào?**  
Trong text generation, `max_new_tokens` giới hạn token mới; `max_length` thường bao gồm cả input và output. Cần kiểm tra semantics cho loại model/API đang dùng.

**7. Dataset card khác model card thế nào?**  
Dataset card mô tả nguồn, cấu trúc, giấy phép và hạn chế dữ liệu; model card mô tả task, cách huấn luyện, hiệu năng, license và hạn chế của model.

### Classification và summarization

**8. Zero-shot classification có nghĩa là model chưa từng được train?**  
Không. Model đã được huấn luyện trước, thường cho NLI; “zero-shot” ở đây là không huấn luyện riêng cho tập nhãn ứng dụng được đưa vào lúc inference.

**9. Score 0.99 có nghĩa là đúng 99%?**  
Không nhất thiết. Đó là score model/pipeline tạo ra; có thể chưa calibrated, đặc biệt khi dữ liệu khác training. Kiểm tra calibration và hiệu năng trên tập đại diện.

**10. QNLI khác extractive QA thế nào?**  
QNLI đánh giá quan hệ giữa câu hỏi và câu ứng viên, thường đưa nhãn entailment; extractive QA dự đoán span câu trả lời trong context. Thứ tự cặp và nhãn phụ thuộc checkpoint.

**11. Extractive và abstractive summarization khác nhau thế nào?**  
Extractive chọn nội dung gốc; abstractive sinh cách diễn đạt mới. Extractive vẫn có thể gây hiểu nhầm do mất ngữ cảnh; abstractive có thêm rủi ro hallucination.

**12. Làm gì khi đầu vào dài hơn context window?**  
Chia theo token và ranh giới nội dung, lưu metadata và overlap phù hợp; sau đó truy xuất hoặc tóm tắt theo tầng. Kiểm thử thông tin xuyên chunk, độ bao phủ và độ trung thực.

### Kỹ thuật và thiết kế

**13. Vì sao cần đúng tokenizer với checkpoint?**  
Vocabulary, ID, special tokens và normalization phải khớp lúc train. Sai tokenizer có thể tạo tensor hợp lệ nhưng ý nghĩa input không khớp, khiến kết quả kém hoặc sai.

**14. Khi nào dùng Auto classes thay vì chỉ dùng pipeline?**  
Khi cần kiểm soát tensor, batching, device, logits, custom threshold, model head hoặc nhiều giai đoạn xử lý. Pipeline vẫn có thể nhận model/tokenizer đã tải riêng.

**15. Vì sao không dùng base `distilbert-base-uncased` như một QA model đã hoàn chỉnh?**  
Base checkpoint không tự có head QA đã được huấn luyện để dự đoán answer span. Chọn checkpoint được fine-tune cho question answering và phù hợp ngôn ngữ/domain.

**16. Thiết kế hệ hỏi đáp PDF dài như thế nào?**  
Trích xuất/OCR → kiểm tra chất lượng → chunk theo token kèm nguồn/trang → index và retrieve → tùy chọn rerank → extractive/generative QA → dẫn nguồn, abstain hoặc chuyển con người khi không đủ căn cứ. Đánh giá retrieval, answer và quyền truy cập riêng.

**17. Làm sao giảm hallucination khi tóm tắt/QA?**  
Dùng context đáng tin, chỉ dẫn nguồn, kiểm tra tính nhất quán với nguồn, thiết kế abstain, đánh giá bằng bộ test khó và human review. Không có biện pháp đơn lẻ nào bảo đảm loại bỏ hoàn toàn hallucination.

**18. Chọn threshold cho hệ phân loại production ra sao?**  
Dùng validation set đại diện và chọn theo precision/recall, chi phí lỗi và tỷ lệ chuyển review; kiểm thử trên test set độc lập, theo dõi drift và calibration sau triển khai.

---

## 11. Checklist ôn tập nhanh

- [ ] Phân biệt Hub, Transformers, Datasets, Spaces và Inference Providers.
- [ ] Đọc model card/dataset card; kiểm tra task, ngôn ngữ, license, training/evaluation và limitations.
- [ ] Giải thích pipeline preprocessing → inference → postprocessing; phân biệt local và remote.
- [ ] Biết `max_new_tokens`, `num_return_sequences` và output `generated_text`.
- [ ] Tải dataset, kiểm tra split/schema, dùng `filter`, `select`; hiểu Arrow và tránh leakage.
- [ ] Phân biệt sentiment, grammar acceptability, QNLI và zero-shot; không suy luận ý nghĩa `LABEL_0` theo thói quen.
- [ ] Giải thích single-label/multi-label, score so với calibrated probability và cách chọn threshold.
- [ ] So sánh extractive/abstractive; nhận diện hallucination và rủi ro mất ngữ cảnh.
- [ ] Dùng đúng tokenizer/model head, hiểu `input_ids`, `attention_mask`, padding/truncation và logits.
- [ ] Phân biệt extractive QA, generative QA và retrieval; xử lý PDF scan, context dài, no-answer và citations.
- [ ] Nêu được metric, privacy, latency, cost, logging, versioning và human review cho production.

## 12. Nguồn học

Tài liệu này đã đối chiếu `Summary.txt`, `Transcript.txt` của cả bảy bài và hai bộ slide PDF duy nhất. Các bản PDF cùng chương trong các thư mục bài có nội dung trùng nhau.

1. [Introduction to Hugging Face](./1.%20Getting%20Started%20with%20Hugging%20Face/1.Introduction%20to%20Hugging%20Face/) — Hub, model card và các thư viện.
2. [Running Hugging Face models](./1.%20Getting%20Started%20with%20Hugging%20Face/2.Running%20Hugging%20Face%20models/) — local inference, pipeline và provider.
3. [Hugging Face Datasets](./1.%20Getting%20Started%20with%20Hugging%20Face/3.Hugging%20Face%20Datasets/) — dataset card, Arrow, filter/select.
4. [Text classification](./2.Building%20Pipelines%20with%20Hugging%20Face/1.Text%20classification/) — sentiment, grammar, QNLI, zero-shot.
5. [Text summarization](./2.Building%20Pipelines%20with%20Hugging%20Face/2.Text%20summarization/) — extractive và abstractive.
6. [Auto Models and Tokenizers](./2.Building%20Pipelines%20with%20Hugging%20Face/3.Auto%20Models%20and%20Tokenizers/) — tokenizer, Auto classes và pipeline.
7. [Document Q&A](./2.Building%20Pipelines%20with%20Hugging%20Face/4.Document%20Q%26A/) — đọc PDF và question-answering.

Tham khảo chính thức: [Hub](https://huggingface.co/docs/hub/index), [Transformers](https://huggingface.co/docs/transformers/index), [Datasets](https://huggingface.co/docs/datasets/index), [Inference Providers](https://huggingface.co/docs/inference-providers/en/index).
