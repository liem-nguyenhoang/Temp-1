# Pinecone cho AI Engineer — Tổng hợp kiến thức và ôn phỏng vấn

## 1. Phạm vi và bản đồ kiến thức

Tài liệu tổng hợp ba chương và 11 bài của khóa **Building AI Applications with Pinecone**: giới thiệu và quản lý index; thao tác vector; tối ưu ingestion, multitenancy, semantic search và RAG. Nguồn gồm transcript, summary và các bản tổng hợp theo chương có đối chiếu slide. Trong mỗi chương, các file PDF là bản sao của cùng một bộ slide. Mục **Mở rộng** bổ sung góc nhìn thiết kế và vận hành để chuẩn bị phỏng vấn; không phải mọi chi tiết đều được dạy trực tiếp trong khóa.

> **Cảnh báo phiên bản:** Khóa học minh họa Python **Vectors API** với vector do ứng dụng tạo. Tài liệu Pinecone hiện khuyến nghị dự án mới dùng **Documents API**; hai loại index/API không hoán đổi chỉ bằng cách đổi tên phương thức. Kiểm tra tài liệu, loại index, phiên bản SDK, giới hạn và giá trước khi triển khai. Xem [mục 13](#13-api-của-khóa-học-và-api-hiện-hành).

```text
OFFLINE / INGESTION
Nguồn dữ liệu -> làm sạch & chia chunk -> embedding -> record
             -> batch upsert -> index / namespace

ONLINE / RETRIEVAL
Câu hỏi -> embedding tương thích -> query + filter -> top-k chunks
        -> semantic search: trả nội dung liên quan
        -> RAG: context + câu hỏi -> LLM -> câu trả lời + nguồn
```

### Tóm tắt 60 giây

Pinecone là dịch vụ dữ liệu được quản lý, hỗ trợ tìm kiếm dựa trên vector. Ta chọn index theo embedding model, dimension, metric và yêu cầu triển khai; lưu record gồm ID, vector và metadata vào namespace phù hợp. **Fetch** lấy record theo ID; **query** tìm các vector tương tự và có thể lọc bằng metadata. **Upsert** thêm mới hoặc thay thế toàn bộ record cùng ID; **update** thay đổi phần được chỉ định. Trong RAG, các chunk truy xuất được đưa vào prompt làm bằng chứng, nhưng không bảo đảm câu trả lời đúng. Hệ thống production cần authorization ở backend, ingestion tin cậy, xử lý eventual consistency, đánh giá retrieval/generation và theo dõi chi phí.

## 2. Nền tảng: embedding, index và record

### 2.1. Pinecone giải quyết vấn đề gì?

- **Embedding model** chuyển văn bản hoặc dữ liệu khác thành vector số trong một không gian đặc trưng. Nội dung có liên quan thường được biểu diễn gần nhau theo mục tiêu huấn luyện của model.
- **Pinecone** lưu và lập chỉ mục dữ liệu để truy xuất, tìm kiếm và quản lý record. Trong ví dụ khóa học, ứng dụng tự tạo embedding trước khi gửi vector.
- **LLM** sinh câu trả lời; nó không phải là vector database. Semantic search có thể dùng độc lập mà không cần LLM.
- Ứng dụng: tìm kiếm ngữ nghĩa, chatbot hỏi đáp, gợi ý nội dung và các hệ thống GenAI khác.

Tương đồng vector không đồng nghĩa với đúng sự thật, cùng từ khóa, phù hợp quyền truy cập hoặc đủ bằng chứng để trả lời.

### 2.2. Cấu trúc dữ liệu

```text
Organization -> Project -> Index -> Namespace -> Record
                                                ├── ID
                                                ├── vector values
                                                └── metadata
```

| Thành phần | Ý nghĩa và quyết định quan trọng |
|---|---|
| Organization / project | Phạm vi quản trị, quyền, billing và tài nguyên; kiểm tra RBAC thực tế, cấp quyền tối thiểu. |
| Index | Tài nguyên lưu/truy vấn; cấu hình phụ thuộc loại index/API, dimension, metric, cloud và region. |
| Namespace | Phân vùng dữ liệu trong index; các thao tác thông thường nhắm vào một namespace. |
| ID | Định danh record trong namespace; cùng ID có thể tồn tại ở namespace khác. |
| Vector | Dãy số biểu diễn dữ liệu; dense vector có số chiều phải khớp index. |
| Metadata | Thuộc tính như `document_id`, `title`, `year`, `source`, `tenant_id`, version; dùng truy vết và filter. |

Một record theo Vectors API:

```python
record = {
    "id": "doc-42/chunk-0",
    "values": [0.12, -0.07, 0.31],
    "metadata": {"source": "doc-42", "category": "ai", "year": 2024},
}
```

Vector ba chiều chỉ minh họa hình dạng dữ liệu; nó không phải embedding ngữ nghĩa thực tế và chỉ khớp index ba chiều. Metadata cần tuân theo kiểu và giới hạn API hiện hành; không lưu secret hay dữ liệu cá nhân không cần thiết.

### 2.3. Dimension và tính tương thích embedding

**Dimension** là số phần tử của vector. Index của khóa học dùng 1.536 chiều do model trong ví dụ tạo vector có kích thước đó; đây không phải yêu cầu chung của Pinecone.

Các invariant:

1. Mọi vector ghi và query phải có dimension khớp index.
2. Query và document phải ở **cùng không gian embedding tương thích**: cùng model/version và cấu hình xử lý phù hợp. Cùng dimension là cần nhưng không đủ.
3. Với model có cách encode query và document khác nhau, dùng đúng encoder, prefix hoặc input type theo hướng dẫn model.
4. Chọn metric, normalization và preprocessing phù hợp model; lưu version để có thể tái lập.
5. Đổi model, dimension hoặc chunking có thể cần re-embed/reindex, đánh giá lại và lập kế hoạch migration/rollback.

Kiểm tra dimension trước khi ghi:

```python
def validate_vectors(records, dimension):
    if not records:
        raise ValueError("Danh sách record rỗng")
    invalid_ids = [r["id"] for r in records if len(r["values"]) != dimension]
    if invalid_ids:
        raise ValueError(f"Sai dimension: {invalid_ids}")
```

`all(...)` trên iterable rỗng trả `True`; nếu yêu cầu phải có record thì kiểm tra rỗng riêng. Dimension đúng không chứng minh vector hợp lệ về ngữ nghĩa hay đến từ đúng model.

## 3. Tạo, quản lý và chọn index

### 3.1. Các lựa chọn

| Lựa chọn | Cần cân nhắc |
|---|---|
| Dimension / metric | Khớp output và khuyến nghị embedding model; metric được chọn khi tạo index vector. |
| Cloud / region | Vị trí dữ liệu, latency, tính sẵn sàng, tuân thủ và chi phí; phụ thuộc gói và vùng được hỗ trợ. |
| Serverless | Dịch vụ tự quản lý tài nguyên và scale; không có nghĩa miễn phí, không giới hạn hay latency bằng 0. |
| Pod-based | Bài học mô tả chọn loại/số pod theo capacity và throughput; tính khả dụng và giá tùy sản phẩm/gói hiện hành. |

Serverless có thể kinh tế hơn với một số workload, nhưng không luôn rẻ hơn. So sánh bằng dữ liệu, tần suất ingest/query, latency mục tiêu, giới hạn và biểu giá thực tế.

### 3.2. Vòng đời index

1. Tạo project, API key và client; bảo vệ key, dùng secret manager và quyền tối thiểu.
2. Tạo index với tên, dimension, metric, loại triển khai và region phù hợp.
3. Liệt kê/mô tả index và **chờ ready có timeout**; tạo tài nguyên và sẵn sàng phục vụ không nhất thiết đồng thời.
4. Kết nối đúng index/host, thực hiện ingest/query, theo dõi stats và lỗi.
5. Khi ngừng dùng, xác minh phụ thuộc, backup/khôi phục và quyền trước khi xóa.

Các thao tác tạo, liệt kê, mô tả và xóa index thuộc **control plane**; upsert, query và fetch là thao tác dữ liệu. `describe_index_stats()` cung cấp thông tin như dimension và count theo namespace; count có thể chưa cập nhật ngay. Với serverless on-demand, `index_fullness = 0` không chứng minh index rỗng hay biểu thị chính xác phần trăm dung lượng.

Lỗi 404 có thể do sai tên, project, host hoặc tài nguyên không tồn tại; kiểm tra thông báo thay vì mặc định một nguyên nhân. **Xóa index là thao tác phá hủy toàn bộ dữ liệu trong index**, khác xóa một record.

## 4. Similarity metric và ý nghĩa score

Với hai vector khác vector zero `x`, `y`:

| Metric | Công thức | Trực giác |
|---|---|---|
| Cosine similarity | `(x · y) / (||x|| ||y||)` | Đo góc/hướng, không phụ thuộc độ lớn; giá trị lớn hơn tương ứng hướng gần hơn. Không xác định về toán học với vector zero. |
| Dot product | `Σ xᵢyᵢ` | Phụ thuộc cả hướng lẫn độ lớn; có thể hữu ích nếu model dùng thông tin độ lớn. |
| Euclidean distance | `sqrt(Σ (xᵢ − yᵢ)²)` | Khoảng cách hình học; nhỏ hơn nghĩa là gần hơn. |

Nếu **cả hai vector chuẩn hóa L2** về norm 1, cosine bằng dot product và bình phương Euclidean bằng `2 − 2 × cosine`; thứ hạng lý tưởng tương đương. Không tự chuẩn hóa nếu model cần độ lớn.

Chọn metric theo model và benchmark, không chỉ theo độ phổ biến. Metric được đặt lúc tạo index vector; muốn đổi cần kế hoạch index mới và migration. Trường `score` phụ thuộc metric/API: kiểm tra định nghĩa và chiều sắp xếp của phiên bản sử dụng. **Score không mặc định là xác suất hay phần trăm đúng** và không nên so sánh trực tiếp giữa các model/index khác nhau. Ngưỡng phải được hiệu chỉnh trên dữ liệu đánh giá.

## 5. Ingestion và thao tác vector

### 5.1. Upsert

Trong cùng namespace, `upsert` thêm record khi ID chưa tồn tại và **thay thế toàn bộ record** khi ID đã tồn tại. Không giả định metadata bị bỏ sót sẽ được merge/giữ lại. ID ổn định giúp retry cùng payload mà không tạo bản sao, nhưng request cũ đến muộn vẫn có thể ghi đè version mới.

Ví dụ sau dùng **legacy Vectors API**; giả định `index` đã kết nối index ba chiều, namespace `demo` và SDK tương thích. Đây là ví dụ học tập, không phải một chương trình production hoàn chỉnh.

```python
records = [
    {
        "id": "doc-1/chunk-0",
        "values": [0.1, 0.2, 0.3],
        "metadata": {"text": "Demo text", "genre": "documentary", "year": 2020},
    },
    {
        "id": "doc-2/chunk-0",
        "values": [0.3, 0.1, 0.2],
        "metadata": {"text": "Another demo", "genre": "comedy", "year": 2023},
    },
]
validate_vectors(records, dimension=3)
response = index.upsert(vectors=records, namespace="demo")
print(response)
```

Kiểm tra response, sau đó xác minh record hoặc truy vấn với retry/timeout phù hợp. Count không tăng có thể do ID đã tồn tại, đang xem sai namespace, hoặc thống kê cập nhật trễ.

### 5.2. Fetch và query

| | Fetch | Query |
|---|---|---|
| Đầu vào | ID đã biết | Query vector, hoặc ID làm điểm xuất phát nếu API hỗ trợ |
| Kết quả | Record tương ứng ID | Tối đa `top_k` record tương tự theo metric |
| Mục đích | Xem, debug, kiểm tra record | Semantic search, retrieval cho RAG |
| Ví von | Tra sách theo ISBN | Tìm sách tương tự |

```python
fetched = index.fetch(ids=["doc-1/chunk-0"], namespace="demo")
for record_id, item in fetched.vectors.items():
    print(record_id, item.values, item.metadata)

result = index.query(
    namespace="demo",
    vector=[0.1, 0.2, 0.3],
    top_k=3,
    include_metadata=True,
    include_values=False,
)
for match in result.matches:
    print(match.id, match.score, match.metadata)
```

Fetch không bảo đảm mọi ID yêu cầu đều có trong response. Query bằng ID để tìm **vector tương tự** không giống fetch chính record đó. `top_k` là số kết quả tối đa, không bảo đảm có đủ hoặc tất cả liên quan. Vector values thường không cần trả về cho RAG và làm payload lớn hơn. Tên tham số của Vectors API là **`include_metadata`**, không phải `include_metadatas` như một số đoạn trong bài.

### 5.3. Update và delete

```python
# Chỉ update các metadata field được chỉ định.
index.update(
    namespace="demo",
    id="doc-1/chunk-0",
    set_metadata={"genre": "comedy", "rating": 5},
)

# Update vector; dimension phải khớp index.
index.update(namespace="demo", id="doc-1/chunk-0", values=[0.2, 0.1, 0.4])

# CẢNH BÁO: các lệnh sau là những lựa chọn xóa riêng, phá hủy dữ liệu.
index.delete(namespace="demo", ids=["doc-1/chunk-0"])
index.delete(namespace="demo", filter={"genre": {"$eq": "comedy"}})
index.delete(namespace="demo", delete_all=True)
```

`set_metadata` ghi đè hoặc thêm các field được nêu, giữ các field khác; nó không tự thay vector. Nếu nội dung ngữ nghĩa thay đổi, cần re-embed và đồng bộ record. Tham số update vector trong ví dụ là **`values`**, không phải `vector=` như một summary của khóa.

Delete theo filter có thể xóa **mọi** record khớp trong namespace. `delete_all=True` làm trống namespace; tài liệu Vectors API hiện hành phân biệt thao tác này với xóa chính namespace, khác diễn giải trong transcript. Trước khi xóa diện rộng cần xác minh môi trường, namespace, tập record/filter, quyền phê duyệt và kế hoạch phục hồi. Xóa ở Pinecone không tự xóa nguồn gốc, cache, bản sao hoặc backup.

### 5.4. Eventual consistency

Ghi/xóa thành công không bảo đảm mọi lần fetch/query sau đó ngay lập tức phản ánh trạng thái mới. Dùng cơ chế kiểm tra freshness phù hợp, retry có giới hạn và timeout; thiết kế UX/SLA theo độ trễ thực tế. Không kết luận ghi thất bại chỉ vì stats hoặc query tức thời chưa đổi.

## 6. Metadata filtering

Metadata có thể gồm string, number, boolean và list of strings theo hỗ trợ của API. Filter kết hợp điều kiện có cấu trúc với similarity search, ví dụ chỉ tìm tài liệu thuộc thể loại và khoảng thời gian nhất định.

| Toán tử | Ý nghĩa | Ví dụ Python |
|---|---|---|
| `$eq`, `$ne` | Bằng, khác | `{"genre": {"$eq": "documentary"}}` |
| `$gt`, `$gte` | Lớn hơn, lớn hơn hoặc bằng | `{"year": {"$gte": 2020}}` |
| `$lt`, `$lte` | Nhỏ hơn, nhỏ hơn hoặc bằng | `{"year": {"$lt": 2025}}` |
| `$in`, `$nin` | Thuộc / không thuộc tập | `{"genre": {"$in": ["comedy", "documentary"]}}` |
| `$exists` | Có hoặc không có field | `{"year": {"$exists": True}}` |
| `$and`, `$or` | Kết hợp điều kiện | `{"$or": [{"year": 2020}, {"year": 2021}]}` |

```python
result = index.query(
    namespace="demo",
    vector=[0.1, 0.2, 0.3],
    top_k=5,
    filter={
        "$and": [
            {"genre": {"$eq": "documentary"}},
            {"year": {"$gt": 2019}},
        ]
    },
    include_metadata=True,
)
```

`year > 2019` không gồm 2019. Kiểm tra type, field bị thiếu và semantics list theo API đang dùng. Filter chặt giúp loại record không phù hợp nghiệp vụ nhưng có thể làm giảm recall; không bảo đảm latency hay chi phí luôn giảm. **Filter không thay thế authentication/authorization.**

## 7. Batching và performance tuning

### 7.1. Vì sao batch?

API giới hạn kích thước payload, số record và tốc độ request. Batching gom nhiều record vào một request để giảm round trip và kiểm soát payload. Batch quá lớn có thể vượt giới hạn hoặc tốn bộ nhớ; `100` trong khóa học chỉ là ví dụ, không phải giá trị tối ưu phổ quát.

```python
from itertools import islice

def chunks(iterable, batch_size=100):
    if batch_size <= 0:
        raise ValueError("batch_size phải lớn hơn 0")
    iterator = iter(iterable)
    while batch := tuple(islice(iterator, batch_size)):
        yield batch

for batch in chunks(records, batch_size=100):
    index.upsert(vectors=list(batch), namespace="demo")
```

Generator xử lý iterable rỗng và batch cuối không đầy, chỉ giữ thêm một batch trong bộ nhớ; nếu đầu vào vốn là list thì list vẫn chiếm bộ nhớ. Đặt giới hạn cả số record và byte sau serialization, đồng thời kiểm tra giới hạn embedding API. `np.array_split(df, len(df) / batch_limit)` trong slide không an toàn: `/` cho float trong khi số phần chia cần là số nguyên dương, và dữ liệu rỗng cũng cần xử lý.

### 7.2. Sequential so với concurrent

| Cách | Ưu điểm | Đánh đổi |
|---|---|---|
| Sequential | Đơn giản, dễ theo dõi lỗi | Có thể chậm vì đợi từng round trip. |
| Concurrent/parallel | Có thể tăng throughput khi bị giới hạn bởi network | Dễ gặp 429, timeout và partial failure; cần giới hạn concurrency. |

Khóa học dùng `pool_threads`, `async_req=True`, rồi `.get()` từng kết quả. Đây là cú pháp SDK theo bài học, cần kiểm tra phiên bản đang dùng. Gửi async mà không đợi response không chứng minh ghi thành công.

**Thiết kế ingestion tin cậy — mở rộng:**

1. Dùng bounded concurrency, backpressure và rate limiting; batching một mình không ngăn 429.
2. Retry lỗi tạm thời như 429/timeout/một số 5xx với exponential backoff, jitter, giới hạn lần thử và `Retry-After` khi có. Không retry vô hạn lỗi input/dimension/auth.
3. Theo dõi kết quả từng batch, checkpoint, log và đưa partial failure ra vận hành; timeout có thể để lại trạng thái ghi chưa xác định.
4. Dùng ID ổn định theo document/chunk và chiến lược version/thứ tự ghi. UUID ngẫu nhiên mới mỗi lần chạy như ví dụ bài học có thể tạo record trùng.
5. Khi tài liệu thay đổi hoặc bị xóa, xóa chunk cũ, đồng bộ metadata và cache. Cân nhắc bulk import cho tải rất lớn theo điều kiện hỗ trợ, thay vì mặc định luôn upsert.
6. Đo throughput, p95/p99 latency, lỗi 429/5xx, payload, chi phí; tăng concurrency không luôn nhanh hơn.

## 8. Multitenancy và isolation

**Multitenancy** là nhiều khách hàng/tổ chức dùng chung hệ thống nhưng cần tách dữ liệu và quyền.

```text
Index: support-knowledge
├── namespace: tenant-a -> document và chunk của A
└── namespace: tenant-b -> document và chunk của B
```

Trong ví dụ Vectors API của khóa, upsert vào namespace mới có thể tạo namespace ngầm; truyền namespace nhất quán khi ghi, fetch, query, update và delete. Cùng một ID ở hai namespace là hai record khác nhau.

| Chiến lược | Lợi ích | Đánh đổi |
|---|---|---|
| Namespace/tenant | Phân vùng rõ, query theo tenant, dễ xác định phạm vi dữ liệu | Cần routing đúng; cross-tenant search cần thiết kế fan-out/hợp nhất và quota. |
| Metadata filter trong namespace chung | Linh hoạt theo tenant, ACL, tags; hữu ích cho dữ liệu chia sẻ | Phải áp filter đúng trong mọi đường truy cập; sai filter có thể lộ dữ liệu. |
| Index riêng/tenant | Phân tách ở mức index, có thể khác cấu hình | Nhiều tài nguyên, quota, chi phí/vận hành; không mặc định có compute vật lý riêng. |

**Ranh giới bảo mật:** backend xác thực user, kiểm tra quyền rồi tự ánh xạ sang namespace/filter được phép; không tin namespace hoặc tenant ID client tự gửi. Có thể kết hợp namespace/tenant với filter theo ACL bên trong tenant. Kiểm tra cả nguồn dữ liệu, cache key, logs, API key và kênh export. Tìm xuyên tenant chỉ fan-out sang phạm vi đã được authorize và hợp nhất có kiểm soát.

Offboarding cần xử lý Pinecone, dữ liệu nguồn, bản sao, cache và backup theo retention policy; xác minh xóa ở từng hệ thống.

## 9. Semantic search

### 9.1. Pipeline

1. Thu thập, làm sạch và chia tài liệu thành chunk; lưu `document_id`, `chunk_id`, text hoặc con trỏ, title, source và version.
2. Tạo embedding cho từng chunk và ghi vào đúng index/namespace bằng batch.
3. Embed query bằng model/cấu hình tương thích.
4. Query với `top_k`, namespace và filter; trả về ID, score, metadata.
5. Hiển thị kết quả hoặc dùng chúng làm context cho RAG.

Khóa học dùng dữ liệu SQuAD để minh họa; slide dùng model `text-embedding-3-small` và dimension mặc định 1.536. Một summary lại dùng model/cú pháp OpenAI cũ; không trộn embedding hoặc snippet từ các model/phiên bản khác nhau. Giá trị điểm cao chỉ thể hiện thứ hạng theo metric, không chứng minh tài liệu chứa câu trả lời.

### 9.2. Cải thiện retrieval — mở rộng

- **Chunking:** chunk quá lớn làm loãng ý và tăng token; quá nhỏ làm mất ngữ cảnh. Chia theo cấu trúc/ngữ nghĩa, thử overlap vừa đủ, giữ metadata và đánh giá trên dữ liệu thật.
- **Hybrid search:** semantic hữu ích với paraphrase; lexical/BM25 thường mạnh với tên riêng, mã lỗi và từ khóa chính xác. Fusion kết hợp các ứng viên; kiểm tra khả năng API hiện dùng.
- **Reranking:** lấy tập ứng viên rộng rồi xếp hạng lại để cải thiện relevance, đổi lấy latency/chi phí.
- **Top-k:** tăng k có thể tăng recall nhưng cũng tăng nhiễu và token; không mặc định càng lớn càng tốt.
- **ANN:** tìm kiếm lân cận gần đúng có thể đánh đổi recall, latency và tài nguyên; so với exact nearest neighbors trên mẫu khi cần đo chất lượng thuật toán tìm kiếm.

## 10. RAG chatbot với Pinecone và OpenAI

### 10.1. Luồng hoạt động

```text
User query -> embed -> Pinecone query -> top-k chunk + metadata
           -> lọc/rerank, tạo context -> instruction + context + query
           -> LLM completion -> câu trả lời + citation/nguồn
```

Trong bài học, dữ liệu là YouTube transcript: text, title, URL và các thuộc tính khác được lưu metadata. Hàm retrieval embed câu hỏi và lấy text/nguồn; hàm tạo prompt ghép context với query; hàm question answering gọi chat completion và đính kèm nguồn.

RAG cung cấp bằng chứng ngoài model, **không cập nhật trọng số như fine-tuning** và không bảo đảm loại bỏ hallucination. Dữ liệu có mới hay không phụ thuộc ingestion và đồng bộ; retrieval tốt cũng chưa đủ bảo đảm câu trả lời đúng.

### 10.2. Minh họa retrieval

Giả sử `index` đã có dữ liệu, `embed_query` là hàm của ứng dụng trả vector đúng model/dimension, và `authorized_namespace` do backend xác định sau khi kiểm tra quyền:

```python
def retrieve(question, authorized_namespace, top_k=3):
    result = index.query(
        namespace=authorized_namespace,
        vector=embed_query(question),
        top_k=top_k,
        include_metadata=True,
        include_values=False,
    )
    return [
        {"id": match.id, "score": match.score, "metadata": match.metadata}
        for match in result.matches
    ]
```

Đây là đoạn minh họa, không tự cấu hình SDK, embedding, authentication hay error handling. Trong slide, hàm nhận `namespace` nhưng lại hard-code namespace bên trong; không sao chép lỗi đó, đặc biệt trong hệ thống đa tenant.

### 10.3. Từ demo tới production — mở rộng

- **Không đủ bằng chứng:** cho phép trả lời “không đủ thông tin”; ngay cả kết quả top-k không rỗng vẫn có thể không liên quan.
- **Context:** lọc/rerank, loại trùng, giới hạn token và chỉ đưa dữ liệu được phép đọc vào prompt.
- **Citation:** giữ ID, title, URL/vị trí và version; kiểm tra nguồn có thật sự hỗ trợ từng claim. Danh sách tất cả kết quả retrieve không tự chứng minh citation chính xác.
- **Prompt injection:** nội dung truy xuất là dữ liệu không đáng tin, có thể chứa chỉ dẫn độc hại. Phân tách instruction/data, hạn chế quyền tool và kiểm tra đầu ra; prompt đơn lẻ không phải ranh giới bảo mật chắc chắn.
- **Độ mới:** đồng bộ tài liệu thay đổi/xóa, xử lý consistency và cache invalidation; không để chunk cũ tồn tại mãi.
- **Observability:** trace embedding → retrieval → generation, theo dõi lỗi, latency, token và chi phí nhưng tránh log secret/PII; dùng timeout, quota và retry có giới hạn.

## 11. Đo lường chất lượng, latency và chi phí

### 11.1. Đánh giá theo từng tầng

Tạo bộ câu hỏi có tài liệu/chunk liên quan và đáp án hoặc bằng chứng; tách tập phát triển/kiểm thử theo nguồn hoặc thời gian để hạn chế leakage.

| Tầng | Metric và câu hỏi |
|---|---|
| Retrieval | Recall@k = số tài liệu liên quan được tìm thấy trong top-k / tổng số tài liệu liên quan; Precision@k = số liên quan trong top-k / k. MRR đo nghịch đảo thứ hạng kết quả liên quan đầu tiên; nDCG xét thứ hạng và mức liên quan. Chọn quy ước khi có ít hơn k kết quả. |
| Generation | Answer correctness, groundedness/faithfulness, tính đúng của citation, khả năng từ chối khi thiếu bằng chứng. |
| Vận hành | p50/p95 latency, throughput, lỗi, chi phí, tỷ lệ kết quả rỗng, freshness và cách ly tenant. |

Đánh giá riêng các nhóm ngôn ngữ, tenant, query mơ hồ, tên riêng/mã lỗi, tài liệu mới/cũ, dữ liệu trùng và câu hỏi không có đáp án. Có thể cần human review cho mẫu khó và hồi quy trước rollout.

### 11.2. Read units và write units

- **RU** đo tài nguyên đọc của fetch/query/list; **WU** liên quan thao tác ghi như upsert/update/delete.
- Khóa học nêu ví dụ fetch 1 RU cho mỗi 10 record và query tiêu thụ 5 RU. Đây không phải chi phí cố định áp dụng cho mọi thao tác/cấu hình.
- Query cost phụ thuộc mô hình tính phí và kích thước dữ liệu/namespace theo cấu hình; dimension và metadata ảnh hưởng kích thước lưu trữ. `top_k` và payload vẫn ảnh hưởng tài nguyên downstream, latency và có thể egress ngay cả khi mô hình query RU cụ thể không đổi.
- Giá, quota và công thức có thể thay đổi theo API/gói/capacity. Kiểm tra [tài liệu chi phí](https://docs.pinecone.io/guides/cost/understand-cost) và [pricing](https://www.pinecone.io/pricing/) trước khi ước lượng; đo workload thực tế.

## 12. Troubleshooting: triệu chứng → kiểm tra

| Triệu chứng | Khả năng và hướng xử lý |
|---|---|
| 400 / sai dimension | So sánh output model với dimension index và kiểm tra mọi vector; không tùy tiện cắt/nối để hết lỗi. |
| 404 / kết nối không được | Kiểm tra tên, host, project, tài nguyên đã tạo và thông báo lỗi. |
| Index mới tạo chưa phục vụ | Chờ trạng thái ready với timeout; xác minh region/loại index. |
| Upsert xong count chưa tăng | ID đã tồn tại, sai namespace hoặc stats/đọc chưa cập nhật; kiểm tra response, ID và freshness. |
| Thiếu metadata sau ghi | Upsert thay thế toàn record; gửi đầy đủ hoặc dùng update từng phần. |
| Query không có kết quả | Kiểm tra namespace, filter, kiểu/field metadata, dữ liệu đã ingest và freshness. |
| Query có kết quả nhưng không liên quan | Kiểm tra model/version, preprocessing, dimension, metric, chunking, filter và tập đánh giá; thử hybrid/rerank. |
| Trả lời sai dù retrieval tốt | Kiểm tra context, prompt, nhiễu, khả năng suy luận và citation; đánh giá generation riêng. |
| Lộ dữ liệu chéo tenant | Kiểm tra authorization, namespace/filter từ backend, cache, logs, nguồn và mọi đường truy cập. |
| Ingestion chậm hoặc 429 | Đo batch size/byte, rate, concurrency và lỗi; điều chỉnh backpressure, retry có giới hạn. |
| Kết quả cũ sau update/delete | Kiểm tra re-embedding, chunk cũ, cache và eventual consistency; xác minh có timeout. |

## 13. API của khóa học và API hiện hành

| | Khóa học: legacy Vectors API | Documents API |
|---|---|---|
| Đơn vị ghi | Record với `id`, `values`, `metadata` | Document với `_id` và các field theo schema |
| Vector | Ứng dụng tạo vector và gửi `values` | Có thể tự cung cấp vector hoặc dùng integrated embedding tùy schema |
| Tìm kiếm | `index.query(...)` trên vector index | Search document theo field/schema; có semantic, full-text hoặc sparse tùy cấu hình |
| Ghi dữ liệu | `index.upsert(vectors=..., namespace=...)` | Document upsert qua API/SDK tương ứng |
| Sử dụng | Học khóa này và bảo trì vector index cũ | Được tài liệu Pinecone khuyến nghị cho dự án mới |

Không giả định index cũ tự biến thành document index: schema, định dạng, SDK, tính năng và migration cần theo hướng dẫn hiện hành. Các summary của khóa chứa cú pháp cũ như `pinecone.init(...)` hoặc `ServerlessSpec(provider=...)`; slide và các phiên bản SDK khác có thể dùng hình thức khác. Cố định phiên bản, tham khảo tài liệu và thử nghiệm trước khi chạy.

Các điểm cần đính chính từ khóa:

1. `include_metadata` là tên tham số Vectors API trong ví dụ, không phải `include_metadatas`.
2. Update vector dùng `values=...` trong ví dụ, không phải `vector=...`.
3. `delete_all` xóa record trong namespace, không nên mặc định nó xóa chính namespace.
4. Filter/batching không tự bảo đảm nhanh hơn hoặc tránh rate limit; cần đo và điều tiết.
5. Random UUID mới mỗi lần ingest có thể nhân bản dữ liệu; `top_k` và score không bảo đảm câu trả lời đúng.
6. Namespace không tự thay thế authorization; không hard-code namespace trong hàm nhận namespace động.

## 14. Câu hỏi phỏng vấn và câu trả lời mẫu

### Cơ bản

**1. Pinecone là gì và khác embedding model như thế nào?**  
Pinecone là dịch vụ dữ liệu được quản lý để lưu, tìm kiếm và thao tác dữ liệu vector. Embedding model tạo vector; LLM có thể dùng context truy xuất được để sinh câu trả lời. Với integrated embedding, dịch vụ có thể thực hiện bước tạo embedding theo cấu hình.

**2. Index khác namespace thế nào?**  
Index là tài nguyên có cấu hình lưu/truy vấn; namespace phân vùng bên trong index. Tôi chọn namespace cho nhóm dữ liệu cùng cấu hình và cân nhắc index/project riêng khi cần cấu hình, khu vực, quản trị hoặc mức phân tách khác.

**3. Hai model cùng 1.536 chiều có thể dùng chung không?**  
Không mặc định. Chúng có thể thuộc không gian embedding khác nhau; query/document phải dùng model, version và cách encode tương thích. Tôi kiểm tra bằng benchmark trước khi migration.

**4. Cosine và dot product khi nào tương đương?**  
Khi cả hai vector đã chuẩn hóa L2 về norm 1, hai giá trị bằng nhau và cho cùng thứ hạng; nếu chưa chuẩn hóa, dot product còn chịu ảnh hưởng độ lớn.

**5. Fetch khác query thế nào?**  
Fetch lấy record theo ID; query xếp hạng các record tương tự vector hoặc ID đầu vào theo metric. Query bằng ID vẫn khác fetch chính ID đó.

### Thao tác và hiệu năng

**6. Upsert khác update thế nào?**  
Upsert thêm mới hoặc thay toàn bộ record cùng ID trong namespace. Update sửa values và/hoặc các metadata field được chỉ định. Đổi nội dung ngữ nghĩa cần re-embed.

**7. Vì sao upsert thành công mà count chưa tăng?**  
Có thể ghi đè ID cũ, nhìn sai namespace hoặc stats cập nhật trễ. Tôi kiểm tra response, ID, namespace và xác minh freshness với timeout.

**8. Filter có luôn giảm latency/chi phí không?**  
Không. Filter giới hạn kết quả hợp lệ về mặt logic; tác động hiệu năng/giá phụ thuộc dữ liệu, hệ thống và cấu hình. Tôi benchmark thay vì mặc định.

**9. Batching có tránh được 429 không?**  
Không. Batching giúp quản lý payload và round trip; vẫn cần kiểm soát rate/concurrency, backpressure, retry có backoff và xử lý partial failure.

**10. Vì sao random UUID có thể gây vấn đề?**  
Tạo UUID mới mỗi lần ingest khiến cùng chunk có ID khác và bị nhân bản. Tôi dùng ID ổn định, versioning và kiểm soát thứ tự cập nhật.

**11. `delete_all` và xóa index khác gì?**  
`delete_all` làm trống record trong namespace được chỉ định theo API; xóa index phá hủy toàn bộ dữ liệu trong index. Cả hai cần xác minh phạm vi và kế hoạch phục hồi.

### Thiết kế AI system

**12. Namespace có tự bảo mật tenant không?**  
Không. Backend phải xác thực, authorize và chọn namespace/filter từ identity đáng tin cậy; đồng thời bảo vệ các đường truy cập, cache và logs.

**13. Semantic search khác keyword search và RAG thế nào?**  
Semantic search tìm theo embedding, hữu ích với paraphrase; lexical search hữu ích với từ khóa/mã chính xác. RAG thêm bước đưa kết quả retrieval vào prompt để sinh câu trả lời.

**14. Tăng top-k luôn tốt hơn?**  
Không. Có thể tăng recall nhưng thêm context nhiễu, latency và token. Tôi đo trên bộ đánh giá, thử reranking và cho phép từ chối khi thiếu bằng chứng.

**15. RAG có loại bỏ hallucination và prompt injection không?**  
Không. Model vẫn có thể bịa, dùng sai nguồn hoặc làm theo tài liệu độc hại. Tôi kiểm soát quyền, xử lý context như dữ liệu không đáng tin, đánh giá groundedness và xác minh citation.

**16. Cập nhật hoặc xóa một tài liệu như thế nào?**  
Xác định các chunk bằng ID/metadata ổn định, tạo embedding mới nếu nội dung thay đổi, ghi version mới, xóa chunk cũ và kiểm tra freshness. Điều phối cache, nguồn dữ liệu và các bản sao theo chính sách.

**17. Đánh giá hệ thống RAG ra sao?**  
Tôi tách retrieval metrics như Recall@k/MRR khỏi correctness, groundedness và citation của generation; đo thêm latency, chi phí, tỷ lệ rỗng, freshness và isolation, có cả câu hỏi không có đáp án.

### Mẫu trả lời thiết kế hệ thống 90 giây

> Tôi xác thực user và ánh xạ tenant sang namespace được phép ở backend. Offline, tôi làm sạch và chia tài liệu thành chunk, gắn ID ổn định cùng nguồn/version, tạo embedding rồi batch upsert với giới hạn rate, retry và theo dõi từng batch. Online, tôi embed câu hỏi bằng cấu hình tương thích, query namespace và filter được phép, sau đó rerank/giới hạn context trước khi đưa vào LLM. Câu trả lời cần có nguồn hoặc nói không đủ bằng chứng; tôi không coi tài liệu truy xuất là instruction đáng tin. Tôi đánh giá retrieval và generation riêng, theo dõi latency/chi phí, kiểm thử truy cập chéo tenant, đồng thời có quy trình cập nhật, xóa và rollback.

## 15. Checklist ôn nhanh

- [ ] Vẽ được pipeline ingestion → retrieval → RAG và phân biệt Pinecone, embedding model, LLM.
- [ ] Giải thích index, namespace, record, metadata, dimension, model/version và metric.
- [ ] So sánh cosine, dot product, Euclidean; giải thích normalization và ý nghĩa score.
- [ ] Viết được ví dụ `upsert`, `fetch`, `query`, filter, `update`, `delete` theo đúng loại API.
- [ ] Nêu eventual consistency, cách xác minh freshness và rủi ro thao tác xóa.
- [ ] Phân tích batch size, byte, concurrency, 429, retry, partial failure và ID ổn định.
- [ ] So sánh namespace, filter và index riêng; giải thích authorization.
- [ ] Nêu chunking, hybrid, reranking, top-k và cách đo retrieval.
- [ ] Thiết kế RAG có nguồn, từ chối khi thiếu bằng chứng và kiểm soát prompt injection.
- [ ] Phân biệt Vectors API của khóa với Documents API hiện hành; kiểm tra SDK, quota và pricing.

## 16. Nguồn và tài liệu đọc tiếp

### Tài liệu trong khóa

Ba bản tổng hợp sau liên kết chi tiết tới transcript, summary và slide của từng bài:

1. [Introduction to Pinecone](<./1.Introduction to Pinecone/output.md>): Introduction to Pinecone indexes; Managing indexes; Vector ingestion.
2. [Pinecone Vector Manipulation in Python](<./2.Pinecone Vector Manipulation in Python/output.md>): Retrieving vectors; Querying vectors; Metadata filtering; Updating and deleting vectors.
3. [Performance Tuning and AI Applications](<./3.Performance Tuning and AI Applications/output.md>): Batching upserts; Multitenancy and namespaces; Semantic search with Pinecone; RAG chatbot with Pinecone and OpenAI.

### Tài liệu chính thức

- [Pinecone Documents API](https://docs.pinecone.io/guides/get-started/documents-api)
- [Legacy Vectors API: upsert](https://docs.pinecone.io/guides/legacy/vectors-api/upsert-vectors), [fetch](https://docs.pinecone.io/guides/legacy/vectors-api/fetch-vectors), [update](https://docs.pinecone.io/guides/legacy/vectors-api/update-vectors), [delete](https://docs.pinecone.io/guides/legacy/vectors-api/delete-vectors)
- [Metadata filtering](https://docs.pinecone.io/guides/search/filter-by-metadata), [multitenancy](https://docs.pinecone.io/guides/data/implement-multitenancy), [data freshness](https://docs.pinecone.io/guides/data/check-data-freshness)
- [Pinecone cost](https://docs.pinecone.io/guides/cost/understand-cost), [limits](https://docs.pinecone.io/reference/quotas-and-limits), [OpenAI embeddings](https://platform.openai.com/docs/guides/embeddings)
