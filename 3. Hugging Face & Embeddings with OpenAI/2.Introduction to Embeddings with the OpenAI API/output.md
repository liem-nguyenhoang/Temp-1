# Introduction to Embeddings with the OpenAI API — Tài liệu ôn phỏng vấn AI Engineer

## 1. Bản đồ kiến thức và phạm vi

Tài liệu tổng hợp toàn bộ ba chương của khóa học: **What are Embeddings?**, **Embeddings for AI Applications**, **Vector Databases**; dựa trên transcript, summary và slide. Các ví dụ production, đánh giá và câu hỏi phỏng vấn được bổ sung để kết nối kiến thức khóa học với công việc AI Engineer.

```text
Text / document
    → chuẩn hóa, chia chunk và bổ sung thông tin cần thiết
    → embedding model → vector
    → lưu vector + ID + metadata + nội dung/đường dẫn
    → vector index
Query → cùng embedding model / cấu hình tương thích
    → nearest-neighbor search + filter → top-k kết quả
    → tùy use case: hiển thị / recommend / RAG / classify
```

**Một câu trả lời ngắn khi phỏng vấn:** Embedding là biểu diễn vector số được học từ dữ liệu, sao cho các input có quan hệ hữu ích với nhau thường gần nhau theo một metric phù hợp. Hệ thống có thể dùng các vector này để semantic search, recommendation, classification và retrieval cho RAG. Chất lượng phụ thuộc model, dữ liệu, cách chunk, metric, index và đánh giá trên bài toán thực tế.

> **Phân biệt:** Các con số về model, giá và API có thể thay đổi. Code minh họa theo Python SDK và Chroma hiện đại; kiểm tra version và tài liệu chính thức trước khi đưa vào production. Không mặc định embedding nắm bắt được toàn bộ ý nghĩa hay luôn cho kết quả đúng.

---

## 2. Embedding là gì?

### 2.1. Từ văn bản đến vector

Embedding model biến một input, ví dụ câu, đoạn hoặc document, thành một vector thực:

$$
f_\theta(x)=\mathbf{v}=[v_1,v_2,\ldots,v_d]\in\mathbb{R}^{d}
$$

- **Input**: text trong phạm vi khóa học; embedding cũng có thể áp dụng cho hình ảnh, âm thanh hoặc dữ liệu khác với model thích hợp.
- **Dimension `d`**: số thành phần của vector; cố định cho một cấu hình model/đầu ra, không phụ thuộc trực tiếp độ dài input hợp lệ.
- Mỗi vector là một điểm trong **embedding space**. Model được huấn luyện để hình học của không gian hữu ích cho một số quan hệ/ngữ cảnh nhất định; “gần” chỉ có nghĩa khi chỉ rõ metric và model.
- Một chiều riêng lẻ không nhất thiết tương ứng với một khái niệm dễ diễn giải như “tích cực” hay “kinh tế”.
- Quan hệ ngữ nghĩa, liên quan theo chủ đề, và giống hệt về nghĩa **không hoàn toàn đồng nhất**. “Bác sĩ” và “bệnh nhân” có thể liên quan dù không phải từ đồng nghĩa.

Ví dụ “Chỉ đường đến siêu thị” và “Làm sao đến cửa hàng?” có ít từ giống nhau nhưng cùng ý định; semantic search có thể tìm được chúng ngay cả khi keyword search bỏ sót. Ngược lại, embedding có thể nhầm khi gặp phủ định, con số, mã sản phẩm, ngữ cảnh chuyên biệt hoặc nội dung nhiều nghĩa.

### 2.2. Embedding, token và LLM

| Khái niệm | Vai trò |
|---|---|
| Token | Đơn vị mã hóa đầu vào; không nhất thiết là một từ. Số token ảnh hưởng giới hạn input và chi phí. |
| Embedding | Vector biểu diễn input trong không gian được học; dùng để đo mức liên quan hoặc làm đặc trưng cho model khác. |
| Embedding model | Sinh embedding, không phải công cụ tạo câu trả lời có căn cứ. |
| Generative LLM | Sinh văn bản/token; trong RAG, nhận câu hỏi cùng ngữ cảnh đã retrieve để tạo câu trả lời. |
| Vector database/index | Lưu, tổ chức và tìm vector gần nhất; không tự đảm bảo tài liệu đúng hoặc câu trả lời đúng. |

Không phải mọi embedding đều phù hợp mọi bài toán hay mọi ngôn ngữ. Cùng số chiều **không** đảm bảo hai model tạo vector cùng không gian: không so sánh hay trộn vector của các model, version, dimension hoặc cách tiền xử lý khác nhau nếu chưa có đảm bảo tương thích.

### 2.3. Model OpenAI và kích thước vector

Theo [hướng dẫn embeddings của OpenAI](https://platform.openai.com/docs/guides/embeddings), cấu hình mặc định được nêu cho:

| Model | Số chiều mặc định | Nhận xét |
|---|---:|---|
| `text-embedding-3-small` | 1.536 | Lựa chọn cân bằng chi phí; được dùng trong slide. |
| `text-embedding-3-large` | 3.072 | Lựa chọn cần benchmark khi muốn đổi chất lượng/chi phí. |

Các model thế hệ 3 hỗ trợ tham số `dimensions` để giảm số chiều. Đây là một trade-off: đo chất lượng trên tập đánh giá thay vì giả định giảm chiều không ảnh hưởng. Một số phiên bản/model khác có thể có cấu hình khác. Giới hạn input trong tài liệu model có thể thay đổi; kiểm tra endpoint và model cụ thể, không cắt theo số ký tự để thay cho đếm token.

**Sửa nhận định của slide:** “OpenAI embeddings luôn có 1.536 chiều” chỉ đúng với cấu hình cụ thể đang trình bày, không đúng cho mọi model hay mọi giá trị `dimensions`.

---

## 3. Tạo embeddings với OpenAI API

### 3.1. Một input và nhiều input

Cài dependency cho các ví dụ cần thiết: `pip install openai numpy scipy scikit-learn matplotlib chromadb tiktoken`. Cấu hình `OPENAI_API_KEY` qua biến môi trường hoặc secret manager, không hard-code hay commit key.

```python
from openai import OpenAI

client = OpenAI()  # Đọc OPENAI_API_KEY từ môi trường.
MODEL = "text-embedding-3-small"

response = client.embeddings.create(
    model=MODEL,
    input=["Chỉ đường đến siêu thị", "Tìm đường đến cửa hàng"],
)

# index là vị trí input tương ứng; không phụ thuộc thứ tự response trả về.
vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
print("Số vector:", len(vectors))
print("Số chiều:", len(vectors[0]))
print("Token sử dụng:", response.usage.total_tokens)
```

- Với một chuỗi vẫn nhận `response.data` là danh sách; dùng `response.data[0].embedding`.
- Có thể dùng `response.model_dump()` để xem dictionary, nhưng truy cập thuộc tính trực tiếp đơn giản hơn.
- Batch nhiều chuỗi giúp giảm số request/overhead; vẫn phải tuân thủ giới hạn số input, token mỗi input, tổng token, rate limit và request size của endpoint hiện hành.
- Bảo toàn ánh xạ **input ID ↔ response index ↔ vector**. Không hard-code chiều; kiểm tra dimension và model/config khi ingest.
- Lưu embedding document để tái sử dụng; thông thường chỉ embed query mới lúc query. Update nội dung cần tính lại vector tương ứng.
- Input rỗng, quá giới hạn, lỗi authentication, quota và rate limit phải được xử lý rõ ràng. Trong production dùng retry có giới hạn, exponential backoff/jitter cho lỗi tạm thời; không retry vô hạn hoặc che giấu lỗi.

Ví dụ helper trả cùng kiểu cho cả chuỗi lẫn danh sách, tương tự bài giảng:

```python
def create_embeddings(texts: str | list[str]) -> list[list[float]]:
    inputs = [texts] if isinstance(texts, str) else texts
    if not inputs or any(not text.strip() for text in inputs):
        raise ValueError("Cần ít nhất một input không rỗng")
    response = client.embeddings.create(model=MODEL, input=inputs)
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]

query_vector = create_embeddings("máy tính")[0]
```

Helper này minh họa một request, **không tự chia batch** hay xử lý văn bản vượt giới hạn.

### 3.2. Quản lý phiên bản embedding

Lưu cùng dữ liệu: model ID/version, dimension, format/phiên bản tiền xử lý và chunking, metric, ID nguồn và thời điểm tạo. Khi đổi model, dimension hoặc format ảnh hưởng embedding:

1. Tạo index/collection phiên bản mới; embed lại **corpus và query** bằng cấu hình tương thích.
2. Backfill, kiểm tra dimension, đếm dữ liệu và chạy offline evaluation; có thể dual-read/so sánh trước khi chuyển traffic.
3. Chuyển traffic có kế hoạch rollback; chỉ xóa index cũ sau khi đã xác minh.

Không giả định có thể đổi embedding function trên collection cũ và giữ các vector cũ.

---

## 4. Đo độ tương đồng và khoảng cách

### 4.1. Cosine similarity và cosine distance

Với hai vector khác vector 0:

$$
\operatorname{cosine\_sim}(\mathbf{a},\mathbf{b})
= \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|_2\|\mathbf{b}\|_2},
\qquad
\operatorname{cosine\_distance}=1-\operatorname{cosine\_sim}
$$

| Quan hệ hướng | Cosine similarity | Cosine distance | Diễn giải |
|---|---:|---:|---|
| Cùng hướng | 1 | 0 | Tương đồng cao nhất theo cosine |
| Vuông góc | 0 | 1 | Không tương quan về hướng |
| Ngược hướng | -1 | 2 | Tương đồng thấp nhất theo cosine |

Cosine similarity càng **lớn** càng gần; cosine distance càng **nhỏ** càng gần. Cosine không xác định nếu có vector 0. Không diễn giải score như xác suất hay dùng một threshold chung cho mọi model, dataset và use case.

```python
from scipy.spatial import distance

print(distance.cosine([1, 0], [0, 1]))  # 1.0
print(distance.cosine([1, 0], [1, 0]))  # 0.0
```

### 4.2. Cosine, dot product và Euclidean

- **Dot product** `a·b`: phụ thuộc cả hướng lẫn độ lớn. Nếu magnitude mang thông tin hữu ích, normalize có thể làm mất thông tin.
- **Euclidean/L2** `||a-b||`: khoảng cách hình học, cũng chịu ảnh hưởng magnitude.
- Nếu **cả hai vector đều L2-normalized**, `a·b = cosine_sim(a,b)` và `||a-b||² = 2 - 2 cosine_sim(a,b)`. Vì vậy thứ tự xếp hạng theo cosine, dot product và L2 tương đương, nhưng **giá trị score/threshold không giống nhau**.
- OpenAI nêu embeddings được chuẩn hóa về độ dài 1 trong [FAQ embeddings](https://platform.openai.com/docs/guides/embeddings); vẫn phải kiểm tra quy ước với model, phép biến đổi và vector khác, ví dụ vector trung bình lịch sử người dùng.
- Chroma có nhiều metric; cấu hình phải được kiểm tra. Không gọi mọi `distance` là cosine distance. Xem [Chroma index configuration](https://docs.trychroma.com/docs/collections/configure).

### 4.3. Tìm top-k chính xác bằng brute force

Offline: embed corpus một lần. Online: embed query, tính cosine distance với mỗi vector, sắp xếp tăng dần và lấy `k`.

```python
from scipy.spatial.distance import cosine

def find_n_closest(
    query_vector: list[float],
    embeddings: list[list[float]],
    n: int = 3,
) -> list[dict[str, int | float]]:
    if n < 1:
        raise ValueError("n phải lớn hơn 0")
    distances = [
        {"index": i, "distance": cosine(query_vector, vector)}
        for i, vector in enumerate(embeddings)
    ]
    return sorted(distances, key=lambda hit: hit["distance"])[:n]
```

Ví dụ giả định vector hợp lệ, cùng dimension và khác 0. `numpy.argmin(distances)` thích hợp nếu chỉ cần một kết quả. Full scan tốn khoảng `O(Nd)` để tính khoảng cách và `O(N log N)` để sort toàn bộ; có thể dùng heap/partial selection thay vì full sort. Đây là baseline chính xác hữu ích để đánh giá ANN, không nhất thiết là phương án tốt nhất ở quy mô lớn.

### 4.4. Trực quan hóa với t-SNE

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# embeddings: danh sách >= 6 vector; topics: nhãn tương ứng.
embeddings_2d = TSNE(n_components=2, perplexity=5, random_state=42).fit_transform(
    np.asarray(embeddings)
)
plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1])
for point, topic in zip(embeddings_2d, topics):
    plt.annotate(topic, point)
plt.show()
```

`perplexity` phải nhỏ hơn số mẫu. t-SNE phù hợp **khám phá/trực quan hóa**, mất thông tin, nhạy hyperparameter và khởi tạo; khoảng cách hoặc kích thước cluster trong 2D không tự động bảo toàn hình học toàn cục. Không dùng biểu đồ làm bằng chứng duy nhất về chất lượng retrieval hoặc mặc định search trên vector 2D.

---

## 5. Semantic search và enriched embeddings

### 5.1. Quy trình

1. Chuẩn bị dữ liệu, làm sạch và chunk khi cần; duy trì ID và metadata.
2. Embed văn bản corpus, lưu/index một lần.
3. Embed query bằng cấu hình tương thích.
4. Tìm top-k theo metric, áp dụng filter; có thể rerank.
5. Trả document, metadata, source ID và score/distance có ý nghĩa.

**Keyword search** hiệu quả cho exact match, thuật ngữ hiếm, số hiệu, lỗi chính tả tùy cấu hình; **semantic search** có thể hiểu paraphrase và liên quan ngữ nghĩa. Không phương pháp nào luôn thắng. Hybrid search kết hợp lexical và dense retrieval, sau đó hợp nhất xếp hạng như RRF; cần đánh giá trên tập query thực.

### 5.2. Enrich nội dung trước khi embed

Bài giảng kết hợp headline, topic và keyword:

```python
def create_article_text(article: dict) -> str:
    return (
        f"Headline: {article['headline']}\n"
        f"Topic: {article['topic']}\n"
        f"Keywords: {', '.join(article['keywords'])}"
    )

articles = [
    {"headline": "GPU thúc đẩy nghiên cứu AI", "topic": "Tech", "keywords": ["AI", "GPU"]},
    {"headline": "Lãi suất thay đổi", "topic": "Business", "keywords": ["tài chính"]},
]
article_texts = [create_article_text(article) for article in articles]
article_vectors = create_embeddings(article_texts)
query_vector = create_embeddings("phần cứng cho trí tuệ nhân tạo")[0]
for hit in find_n_closest(query_vector, article_vectors, n=2):
    print(articles[hit["index"]]["headline"], hit["distance"])
```

Snippet này dùng `create_embeddings` và `find_n_closest` ở trên, gọi API có tính phí; output cụ thể phụ thuộc model. Trong code ứng dụng có thể dùng cấu trúc typed thay `dict` để tránh nhầm kiểu key/index.

**Trade-off:** Field bổ sung giúp disambiguation nhưng cũng tăng token/chi phí và có thể lấn át nội dung, đưa metadata nhiễu hoặc nhãn sai vào vector. Dùng template ổn định, kiểm tra quyền riêng tư, đánh giá có/không enrichment. Không đưa dữ liệu nhạy cảm vào embedding nếu chưa được phép.

### 5.3. Chunking

- Document dài thường được chia thành chunk theo cấu trúc/ngữ nghĩa; lưu `document_id`, `chunk_id`, vị trí, version, title và URL. Chunk phải nằm trong input limit.
- Chunk quá lớn: nhiều chủ đề và khó định vị bằng chứng; quá nhỏ: mất ngữ cảnh, tăng số vector và có thể tách rời ý nghĩa.
- Overlap giúp giữ ngữ cảnh tại ranh giới nhưng tăng chi phí và kết quả trùng. Cần đo trên dataset; không có kích thước hoặc overlap tối ưu chung.
- Retrieval có thể deduplicate, giới hạn số chunk mỗi document và kết hợp parent/neighbor context trước khi đưa vào LLM.

---

## 6. Recommendation systems

### 6.1. Item-to-item recommendation

Embed các item có thể đề xuất và item người dùng đang xem; tính khoảng cách rồi lấy các item gần nhất. Loại chính item đang xem và item đã xem theo **ID**, không chỉ so sánh nguyên văn text. Bài giảng dùng headline, topic, keywords để tìm bài báo liên quan.

### 6.2. Dùng lịch sử người dùng

Với lịch sử gồm `m` vector:

$$
\mathbf{u}=\frac{1}{m}\sum_{i=1}^{m}\mathbf{v}_i
$$

So sánh vector trung bình `u` với các item chưa xem. Có thể dùng **weighted mean** theo độ mới, mức tương tác hoặc thời gian xem: `u = Σ(w_i v_i)/Σw_i`. Cần trọng số hợp lệ và tổng trọng số khác 0.

```python
import numpy as np

# history_vectors: vector của các item đã xem; candidate_vectors: corpus chưa xem.
if len(history_vectors) == 0:
    raise ValueError("Cần ít nhất một item trong lịch sử")
user_vector = np.mean(np.asarray(history_vectors), axis=0)
if np.linalg.norm(user_vector) == 0:
    raise ValueError("Vector trung bình bằng 0, không thể tính cosine")
hits = find_n_closest(user_vector.tolist(), candidate_vectors, n=3)
```

**Lưu ý:** Trung bình có thể làm mất nhiều sở thích khác nhau; hai chủ đề đối lập có thể triệt tiêu. Alternative: truy vấn riêng từng item, kết hợp và deduplicate danh sách; cách này **khác** trung bình vector và có thể giữ tính đa dạng tốt hơn. Có thể kết hợp collaborative filtering, business rules, freshness, diversity và reranking. Cold-start user có thể dùng thông tin onboarding hoặc popular items; cold-start item có thể dùng content embedding.

Đánh giá ngoài similarity: Recall@K/NDCG@K trên dữ liệu tương tác, CTR/conversion, diversity, novelty, fairness và hiệu quả dài hạn. Tránh data leakage theo thời gian; log feedback và đánh giá online bằng A/B test phù hợp.

---

## 7. Classification bằng embeddings

### 7.1. Zero-shot label matching

1. Tạo mô tả có ý nghĩa cho mỗi class, ví dụ “Bài báo về công nghệ phần cứng và AI”, không chỉ dùng nhãn `Tech`.
2. Embed mô tả class một lần và embed văn bản cần phân loại.
3. Tính cosine similarity/distance giữa input và từng class.
4. Chọn class có similarity cao nhất hoặc distance nhỏ nhất.

Trong ví dụ của khóa học, nhãn `Business` được chọn sai cho một bài về GPU/AI; dùng mô tả class rõ hơn cho ra `Tech`. Đây là một ví dụ, **không đảm bảo** mô tả dài hơn luôn tốt hơn.

```python
labels = ["Tech", "Science", "Sport", "Business"]
descriptions = [
    "Bài báo về công nghệ, phần mềm, AI và phần cứng",
    "Bài báo về nghiên cứu và khám phá khoa học",
    "Bài báo về thể thao, trận đấu và vận động viên",
    "Bài báo về doanh nghiệp, thị trường và tài chính",
]
label_vectors = create_embeddings(descriptions)
article_vector = create_embeddings("GPU mới giúp huấn luyện mô hình AI nhanh hơn")[0]
best = find_n_closest(article_vector, label_vectors, n=1)[0]
print(labels[best["index"]], best["distance"])
```

Zero-shot ở đây nghĩa là **không huấn luyện classifier trên ví dụ gán nhãn của task**; không có nghĩa embedding model chưa từng thấy dữ liệu liên quan khi pretrain.

### 7.2. Hạn chế và cải tiến

- Luôn chọn nhãn gần nhất có thể sai ngay cả khi input ngoài phạm vi; score không tự là xác suất. Có thể thêm ngưỡng “unknown/abstain” và margin giữa hai nhãn, hiệu chỉnh bằng validation có nhãn.
- Class có thể chồng lấn, mất cân bằng; với multi-label cần thiết kế ngưỡng/evaluation cho từng class, không ép chỉ một nhãn.
- Đánh giá confusion matrix, precision, recall, macro/micro F1; tách train/validation/test đúng nguồn và thời gian.
- Nếu có dữ liệu gán nhãn: so sánh với k-NN hoặc classifier supervised trên embedding, và fine-tuning/giải pháp khác khi cần. Tránh dùng nhãn thật hay thông tin tương lai trong text được embed gây leakage.
- **Clustering** là unsupervised grouping, không đồng nghĩa classification dù cả hai cùng dùng embedding.

---

## 8. Vector databases và ANN

### 8.1. Tại sao cần vector database?

Khi corpus lớn, lưu vector tách khỏi ứng dụng và dùng index giúp tránh embed lại corpus, giảm công sức quản lý và thường cải thiện latency truy vấn so với full scan. Tuy nhiên index có overhead, và brute-force có thể đủ tốt với dữ liệu nhỏ.

Một record điển hình: `id`, embedding, document hoặc reference đến object store/database khác, metadata như `tenant_id`, loại, ngôn ngữ, ngày, quyền truy cập, model version. Nội dung lớn nên đặt trong document field hoặc external store theo khả năng hệ thống; không nhét toàn bộ document vào metadata chỉ để filter.

**Ước lượng bộ nhớ raw:** `N × d × bytes_per_component`. Với 1 triệu vector × 1.536 × float32 (4 byte) ≈ 6,144 GB thập phân (~5,72 GiB); float64 gấp đôi. Chưa tính index, ID, metadata, document, replica, dữ liệu tạm hay overhead ngôn ngữ. Con số khoảng 13 kB/vector của bài học không phải hằng số chung.

### 8.2. Exact search và approximate nearest neighbor

| | Exact k-NN | ANN |
|---|---|---|
| Kết quả | Tìm đúng top-k theo metric trên tập được tìm | Xấp xỉ, có thể bỏ sót hàng xóm thật |
| Trade-off | Đơn giản, tốt làm ground truth; tốn tính toán khi N lớn | Thường giảm latency, đổi lại recall/index cost |
| Ví dụ | Full scan | HNSW, IVF; tùy hệ thống có thêm kỹ thuật quantization |

HNSW xây graph nhiều tầng để điều hướng tới các vector lân cận. Tăng độ rộng tìm kiếm như `ef_search` thường tăng recall nhưng cũng tăng latency; các tham số build như `ef_construction` và số kết nối ảnh hưởng memory, tốc độ build và chất lượng. Không có cấu hình tối ưu cho mọi workload. Đo **ANN recall@k so với exact top-k** cùng metric, cùng dữ liệu và filter:

$$
\operatorname{ANN\ Recall@k}
=\frac{|\operatorname{ANN}_k \cap \operatorname{Exact}_k|}{k}
$$

Ở đây giả sử đủ `k` kết quả hợp lệ; nếu ít hơn, định nghĩa denominator theo ground truth thực tế. Đừng nhầm metric này với **retrieval Recall@k theo relevance label**.

### 8.3. Chọn giải pháp

- Managed vs self-hosted: so sánh tổng chi phí, vận hành, SLA, bảo mật và khả năng kiểm soát; không mặc định self-hosted rẻ hơn.
- Kiểm tra khả năng filter, hybrid search, multi-tenancy, xóa/cập nhật, backup/restore, scaling, latency, throughput, observability, compliance và data residency.
- Vector search có thể tồn tại trong dedicated vector DB **hoặc** relational DB có extension như PostgreSQL + pgvector, search engine hay thư viện index. NoSQL không đồng nghĩa nhanh hơn SQL và không phải mọi vector DB đều là NoSQL.
- Open-source và thương mại có thể cùng tồn tại trong một sản phẩm; support/compliance phụ thuộc nhà cung cấp và triển khai, không thể kết luận chỉ từ license.

---

## 9. Thực hành ChromaDB

### 9.1. Client, collection và embedding function

Chroma local `PersistentClient` lưu dữ liệu trên disk, phù hợp demo/prototype; client/server hoặc dịch vụ quản lý có thể phù hợp hơn cho triển khai nhiều client. Xác minh đặc tính vận hành theo version và yêu cầu production.

Ví dụ sau để Chroma gọi OpenAI embedding function cho cả document lẫn query. **Mỗi lần chạy tạo collection mới**; dùng một thư mục thử nghiệm mới hoặc đổi tên collection, không chạy lại như thể idempotent.

```python
import os

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

chroma_client = chromadb.PersistentClient(path="./chroma_demo")
embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.environ["OPENAI_API_KEY"],
    model_name="text-embedding-3-small",
)

collection = chroma_client.create_collection(
    name="movie_demo_v1",
    embedding_function=embedding_fn,
    configuration={"hnsw": {"space": "cosine"}},
)

collection.add(
    ids=["m1", "m2", "m3"],
    documents=[
        "Title: Space Song. Description: Một bộ phim ca nhạc ngoài không gian.",
        "Title: Office Life. Description: Phim hài về cuộc sống công sở.",
        "Title: Ocean Voices. Description: Các ca sĩ khám phá đại dương.",
    ],
    metadatas=[
        {"type": "Movie", "release_year": 2022},
        {"type": "Movie", "release_year": 2019},
        {"type": "Movie", "release_year": 2023},
    ],
)
print("Số item:", collection.count())
print("Ví dụ item:", collection.peek())
print("Lấy theo ID:", collection.get(ids=["m1"]))
```

- `ids`, `documents`, `metadatas` phải khớp theo vị trí; ID cần duy nhất trong collection. Có thể cung cấp `embeddings` trực tiếp nếu đã tự tạo; không để collection lặng lẽ dùng model khác.
- `create_collection` báo lỗi nếu tên đã tồn tại; `get_collection` lấy collection đã có. Không dùng `get_or_create_collection` để giả định cấu hình mới đã được áp dụng cho collection cũ.
- Khi mở lại collection, đảm bảo embedding function thực tế tương thích với lúc ingest. Version Chroma khác nhau có thể lưu/khôi phục cấu hình embedding function khác nhau:

```python
collection = chroma_client.get_collection(
    name="movie_demo_v1",
    embedding_function=embedding_fn,
)
```

- Demo đặt cosine rõ ràng. Theo tài liệu cấu hình Chroma, default index space là squared L2; lựa chọn cụ thể có thể chịu ảnh hưởng của cấu hình/embedding function và version. Kiểm tra collection thực tế thay vì giả định.

### 9.2. Query và cấu trúc kết quả

```python
result = collection.query(
    query_texts=["phim có nhiều bài hát"],
    n_results=3,
    include=["documents", "metadatas", "distances"],
)

# Chiều ngoài cùng là từng query; chiều trong là từng kết quả.
for item_id, document, metadata, dist in zip(
    result["ids"][0],
    result["documents"][0],
    result["metadatas"][0],
    result["distances"][0],
):
    print(item_id, dist, metadata, document)
```

- `query_texts` là danh sách, kể cả một query. Có thể query bằng `query_embeddings` khi tự tính vector với model tương thích.
- Kết quả `query()` có dạng danh sách theo query: `ids[i][j]`, `documents[i][j]`, `metadatas[i][j]`, `distances[i][j]` cùng mô tả hit `j` của query `i`. Có thể ít hơn `n_results` nếu dữ liệu/filter không đủ.
- `embeddings` thường không được trả mặc định; yêu cầu qua `include` khi cần. Các trường không được include có thể là `None`; `ids` được trả riêng.
- `get(ids=...)` lấy theo ID, không xếp hạng similarity và trả danh sách phẳng theo item thay vì danh sách lồng theo query. Nếu cần ghép với ID đầu vào, map theo ID thay vì giả định thứ tự.
- Distance phụ thuộc metric của collection: cosine distance nhỏ hơn là gần hơn; squared L2 hoặc inner-product distance có thang khác.

### 9.3. Update, upsert và delete

```python
# Update nội dung: collection dùng embedding function để tạo lại vector.
collection.update(
    ids=["m1"],
    documents=["Title: Space Song. Description: Phim ca nhạc khoa học viễn tưởng."],
)

# Metadata-only update; xử lý metadata theo semantics của Chroma version đang dùng.
collection.update(ids=["m1"], metadatas=[{"type": "Movie", "release_year": 2022}])

# Insert nếu thiếu, update nếu ID đã tồn tại.
collection.upsert(
    ids=["m4"],
    documents=["Title: Music City. Description: Câu chuyện của các nhạc sĩ."],
    metadatas=[{"type": "Movie", "release_year": 2024}],
)

# Chỉ xóa item chỉ định.
collection.delete(ids=["m4"])
```

`update` không phải cơ chế tạo item mới; `upsert` phù hợp đồng bộ theo ID ổn định. Tránh gửi document mới cùng embedding cũ: văn bản và vector phải nhất quán. Metadata-only update thường không cần re-embed; kiểm tra semantics merge/replace của version trước khi cập nhật một phần metadata.

Slide cũng giới thiệu `client.reset()` để xóa toàn bộ database. Đây là thao tác phá hủy, có thể yêu cầu cấu hình cho phép reset; **không dùng trên dữ liệu thật**. Xác thực xóa, retention và backup theo chính sách.

### 9.4. Multiple queries và metadata filtering

```python
result = collection.query(
    query_texts=["phim âm nhạc", "phim về công việc"],
    n_results=3,
    where={
        "$and": [
            {"type": {"$eq": "Movie"}},
            {"release_year": {"$gt": 2020}},
        ]
    },
    include=["documents", "metadatas", "distances"],
)
for query_index, ids in enumerate(result["ids"]):
    print("Query", query_index, ":", ids)
```

Hai query, mỗi query tối đa `n_results` hits; không phải tổng cộng ba kết quả. `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$and`, `$or` cho phép tạo điều kiện; kiểu dữ liệu metadata phải phù hợp phép so sánh, ví dụ `release_year` là số chứ không phải chuỗi.

Để recommend từ nhiều item đã xem, có thể `get(ids=...)` lấy document hoặc vector, query từng item và hợp nhất các danh sách. Lọc ID đã xem và deduplicate; nếu lọc sau khi search, lấy dư ứng viên vì có thể còn ít hơn `k` kết quả hợp lệ. Chỉ dùng metadata filter **không thay thế authorization**: quyền truy cập/tenant isolation phải được enforce tin cậy ở backend và ở tầng lưu trữ phù hợp.

### 9.5. Ước tính chi phí token

```python
import tiktoken

documents = [
    "Headline: GPU và AI. Topic: Tech.",
    "Headline: Lãi suất. Topic: Business.",
]
encoder = tiktoken.encoding_for_model("text-embedding-3-small")
total_tokens = sum(len(encoder.encode(text)) for text in documents)

# Giá giả định để tính ví dụ, USD / 1 triệu input tokens; không phải báo giá.
price_per_million_tokens = 0.02
estimated_usd = total_tokens * price_per_million_tokens / 1_000_000
print(total_tokens, estimated_usd)
```

Trong slide, bài tập lấy `444.463` token và giá minh họa `$0,00002/1.000 token` → `$0,00888926`. Giá hiện tại, đơn vị tính, discount và giới hạn phải kiểm tra tại [OpenAI pricing](https://openai.com/api/pricing/). Tính thêm query embedding, re-index khi đổi model/nội dung, retry, lưu trữ, index, compute và vận hành; token tính thực tế được đối chiếu với usage API.

---

## 10. Thiết kế hệ thống retrieval/RAG cho production

### 10.1. Ingestion và serving

**Offline ingestion**

1. Nhận tài liệu có quyền sử dụng; validate định dạng, phân loại dữ liệu nhạy cảm và loại bỏ duplicate.
2. Parse/normalize, chunk, enrich có kiểm soát; giữ nguồn, version và ACL.
3. Đếm token, chia batch, gọi embedding, xử lý lỗi/rate limit; lưu vector với ID deterministic và metadata tương thích.
4. Upsert, index, kiểm tra số lượng/dimension, nội dung, xóa các chunk cũ khi document thay đổi; theo dõi lỗi và chi phí.

**Online retrieval**

1. Xác thực, xác định tenant/quyền và ràng buộc; validate query.
2. Embed query cùng cấu hình; retrieve top-k với filter được enforce tin cậy.
3. Tùy use case kết hợp lexical/dense, deduplicate, rerank và giới hạn ngữ cảnh.
4. Với RAG: đưa context và nguồn vào LLM, yêu cầu trả lời dựa trên bằng chứng, xử lý trường hợp không đủ thông tin; hiển thị citation có thể kiểm tra.

Embedding retrieval không đảm bảo tính đúng đắn. Nội dung retrieve là **dữ liệu không đáng tin cậy**, có thể chứa prompt injection; không cho nội dung này ghi đè system instructions, cấp quyền hay tự thực thi công cụ. Không log key hoặc dữ liệu nhạy cảm không cần thiết.

### 10.2. Đánh giá theo từng tầng

| Tầng | Cần đo | Ví dụ cải tiến |
|---|---|---|
| Embedding/retrieval | Recall@k, Precision@k, MRR, NDCG@k với relevance labels; phân tích query không tìm thấy | Model, chunking, enrichment, hybrid |
| ANN/index | ANN recall so với exact top-k, latency p50/p95/p99, throughput, memory, chi phí | Tune HNSW, dimension, hạ tầng |
| Reranking | Chất lượng top-k trước/sau rerank và latency | Cross-encoder/reranker, candidate count |
| RAG end-to-end | Mức đúng, groundedness, citation, abstention, task success | Prompt, context selection, nguồn |
| Vận hành | Tỷ lệ lỗi, freshness, index coverage, token/cost, availability | Monitoring, retry, backfill, rollback |

**Ví dụ định nghĩa:** Precision@k = số hit liên quan trong top-k / k; Recall@k = số tài liệu liên quan được tìm thấy trong top-k / tổng số tài liệu liên quan trong tập ground truth cho query. MRR lấy trung bình nghịch đảo vị trí của kết quả liên quan đầu tiên; NDCG tính cả vị trí và mức relevance. Chỉ số phụ thuộc cách xây tập ground truth; tách evaluation theo domain, ngôn ngữ, loại query, tenant và dữ liệu mới.

Không dùng cosine score cao làm bằng chứng hệ thống trả lời đúng. Lựa chọn ngưỡng từ dữ liệu validation, phân tích false positives/negatives và theo dõi drift sau triển khai.

---

## 11. Những điểm cần phản biện trong tài liệu nguồn

| Nội dung trong bài | Cách hiểu chính xác hơn khi phỏng vấn |
|---|---|
| Embedding OpenAI luôn 1.536 chiều | Đúng với model/cấu hình ví dụ, không đúng cho mọi model và `dimensions`. |
| Mỗi vector 1.536 chiều khoảng 13 kB | Phụ thuộc dtype và overhead; raw float32 là 6.144 byte, float64 là 12.288 byte. |
| SQL chậm hơn NoSQL; vector DB là NoSQL | Phụ thuộc workload, index và triển khai; SQL database cũng hỗ trợ vector search. |
| Semantic search hiểu toàn bộ ý định | Model chỉ xấp xỉ quan hệ học được; vẫn có failure cases, cần evaluation và hybrid search. |
| Commercial luôn tốt hơn về compliance/support | Phải đánh giá nhà cung cấp, deployment, hợp đồng và yêu cầu thực tế. |
| Distance trong vector DB mặc định là cosine | Metric tùy collection/version; Chroma có thể dùng squared L2, cosine hoặc inner product. |
| Classification và clustering cùng là classification | Classification gán nhãn theo schema; clustering nhóm dữ liệu không cần nhãn. |
| Ví dụ summary dùng `client.embed()` / `client.store()` của Chroma | Chỉ là pseudo-code không phải API Chroma chuẩn trong ví dụ này; dùng collection `add`, `query`, `get`. |
| Slide có ví dụ `openai.Embedding.create` | Là cú pháp cũ/không nhất quán với SDK hiện đại; dùng `OpenAI().embeddings.create`. |
| Metadata luôn nên tránh chứa text dài | Thực hành phụ thuộc hệ thống; ưu tiên document/external store cho nội dung, metadata cho filter và references. |

---

## 12. Câu hỏi phỏng vấn và trả lời ngắn

1. **Embedding là gì?** Vector được model học để biểu diễn input sao cho một số quan hệ hữu ích có thể được đo bằng metric; không đảm bảo hiểu hoàn hảo.
2. **Tại sao semantic search tìm được paraphrase?** Model map các câu có liên quan gần nhau trong không gian vector dù ít từ chung; cần kiểm tra bằng relevance labels.
3. **Vector dài bao nhiêu?** Phụ thuộc model và cấu hình output. Ví dụ OpenAI `text-embedding-3-small` mặc định 1.536, `large` 3.072.
4. **Cosine similarity khác distance thế nào?** `distance = 1 - similarity`; similarity cao hơn tốt hơn, distance thấp hơn gần hơn.
5. **Khi nào cosine và Euclidean cho cùng ranking?** Khi cả query lẫn corpus đều unit-normalized, chúng là các phép biến đổi đơn điệu của nhau; score số học vẫn khác.
6. **Tại sao không so vector từ hai embedding model khác nhau?** Chúng có thể thuộc hai không gian khác nhau ngay cả khi cùng số chiều. Cần embed lại hoặc dùng cơ chế tương thích được chứng minh.
7. **Tại sao cần vector DB?** Để lưu/index/query vector và metadata ở quy mô phù hợp; ANN có thể giảm latency so với exact scan nhưng phải đo recall.
8. **HNSW đánh đổi gì?** Tăng mức khám phá khi search thường tăng recall và latency; index/build parameters ảnh hưởng memory, thời gian build và chất lượng.
9. **Enriched embedding là gì?** Embed văn bản được tạo từ nhiều trường hữu ích như title/topic/keywords; cần kiểm soát nhiễu, token và leakage.
10. **Recommendation dựa vào nhiều item thế nào?** Trung bình hoặc weighted mean vector lịch sử, hoặc query riêng rồi merge; loại item đã xem và đánh giá diversity.
11. **Zero-shot classification với embedding?** Embed mô tả nhãn và input, chọn label gần nhất; dùng threshold/abstain và đo chất lượng vì nearest label vẫn có thể sai.
12. **Multiple query trong Chroma trả kết quả ra sao?** Một danh sách hits cho từng query, mỗi danh sách tối đa `n_results`; kết quả lồng theo query.
13. **`add`, `update`, `upsert` khác nhau thế nào?** `add` thêm ID mới, `update` sửa item có sẵn, `upsert` thêm hoặc cập nhật theo ID.
14. **Khi đổi model embedding phải làm gì?** Version cấu hình, tạo index mới, re-embed corpus và query, đánh giá, rollout và chuẩn bị rollback.
15. **Làm sao cải thiện retrieval chất lượng kém?** Kiểm tra ingestion/ACL và ground truth, phân tích failure, sau đó thử chunking, model, enrichment, hybrid, reranking và đo lại.
16. **Vector search có đủ cho RAG đúng không?** Không. Cần nguồn phù hợp, quyền truy cập, context selection, generation grounded, citation và đánh giá end-to-end.
17. **Tại sao không dùng một ngưỡng cosine chung?** Score phụ thuộc model, dataset, query và cách tính; hiệu chỉnh bằng validation cho mục tiêu precision/recall.
18. **Làm sao ước tính chi phí?** Đếm token input × đơn giá hiện hành; cộng re-embedding, query, lưu trữ, index, vận hành và kiểm tra usage thực.
19. **t-SNE có chứng minh model tốt không?** Không. Nó hỗ trợ trực quan hóa, có thể làm méo cấu trúc; dùng bài kiểm thử định lượng trên tác vụ thật.
20. **Làm sao ngăn lộ dữ liệu giữa tenant?** Enforce authorization/tenant isolation ở backend và tầng lưu trữ, filter tin cậy, kiểm thử truy cập chéo; không dựa vào prompt hay score.

### Tình huống system design: tìm kiếm tài liệu nội bộ

Trả lời có cấu trúc:

1. Làm rõ số tài liệu, ngôn ngữ, loại query, ACL, freshness, SLA, ngân sách và mục tiêu chất lượng.
2. Thiết kế ingestion có chunk/metadata/ACL, embedding version, idempotent upsert và xóa theo nguồn.
3. Thiết kế retrieval: auth → embedding → filter theo quyền → hybrid/vector retrieval → rerank → trả nguồn; nếu RAG, LLM chỉ tổng hợp context được phép.
4. Benchmark exact vs ANN, Recall@k/NDCG, groundedness, p95 latency và chi phí; phân tích theo tenant, domain, ngôn ngữ.
5. Triển khai giám sát, xử lý failure, bảo vệ dữ liệu, index migration/rollback và human review cho use case rủi ro cao.

---

## 13. Checklist ôn nhanh

- [ ] Giải thích embedding space, model/dimension và giới hạn ngữ nghĩa.
- [ ] Viết được request embedding đơn/batch và giữ đúng mapping input ↔ output.
- [ ] Tính cosine similarity/distance; giải thích normalization và metric của index.
- [ ] Mô tả brute-force top-k và trade-off ANN/HNSW, đo recall so với exact.
- [ ] Thiết kế semantic search, enriched text, chunking và hybrid retrieval.
- [ ] Nêu recommendation theo item/lịch sử, lọc item đã xem và xử lý cold start.
- [ ] Giải thích zero-shot classification, unknown threshold và cách đánh giá.
- [ ] Dùng Chroma collection: create/get, add, query, update/upsert/delete, filter, multiple queries.
- [ ] Ước tính token, vector memory, latency và chi phí tổng thể.
- [ ] Trình bày versioning, re-index, ACL, privacy, observability và evaluation cho RAG.

## 14. Nguồn tham khảo

### Tài liệu trong khóa học

- [Chương 1 — What are Embeddings?](./1.What%20are%20Embeddings%3F/): The wonderful world of embeddings; Investigating the vector space; Text similarity.
- [Chương 2 — Embeddings for AI Applications](./2.Embeddings%20for%20AI%20Applications/): Semantic search and enriched embeddings; Recommendation systems; Embeddings for classification tasks.
- [Chương 3 — Vector Databases](./3.%20Vector%20Databases/): Vector databases for embedding systems; Creating vector databases with ChromaDB; Querying and updating the database; Multiple queries and filtering.
- Mỗi bài có `Summary.txt`, `Transcript.txt` và PDF slide; các PDF trong cùng một chương là bản trùng nội dung.

### Tài liệu chính thức

- [OpenAI: Embeddings guide](https://platform.openai.com/docs/guides/embeddings)
- [OpenAI: Embeddings API reference](https://platform.openai.com/docs/api-reference/embeddings)
- [OpenAI: API pricing](https://openai.com/api/pricing/)
- [Chroma: Collection configuration and distance functions](https://docs.trychroma.com/docs/collections/configure)
- [Chroma: Query and get](https://docs.trychroma.com/docs/querying-collections/query-and-get)
- [scikit-learn: t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
