# Pinecone cơ bản — tài liệu ôn phỏng vấn AI Engineer

## 1. Phạm vi và cách dùng tài liệu

Tài liệu tổng hợp toàn bộ nội dung của ba bài **Introduction to Pinecone indexes**, **Managing indexes** và **Vector ingestion**: transcript, summary và slide PDF. Ba PDF có cùng bộ slide chương 1, không phải ba bộ nội dung độc lập. Các phần ghi “mở rộng” giúp trả lời phỏng vấn, không phải khẳng định khóa học đã trình bày chi tiết.

> **Lưu ý phiên bản, đối chiếu tài liệu chính thức ngày 14/12/2026:** khóa học minh họa **legacy vector index / Vectors API**. Pinecone hiện khuyến nghị dự án mới dùng **document index / Documents API**. Khái niệm embedding, dimension, index, namespace, metadata và upsert vẫn quan trọng, nhưng schema và phương thức API khác nhau. Không trộn hai mẫu code. Xem [mục 8](#8-api-của-khóa-học-và-api-hiện-hành).

## 2. Bức tranh tổng quan

Pinecone là dịch vụ cơ sở dữ liệu được quản lý, hỗ trợ lưu trữ và tìm kiếm dữ liệu bằng vector. Một ứng dụng thường chuyển dữ liệu thành **embedding** — dãy số biểu diễn nội dung — rồi tìm các vector có độ tương đồng cao với vector của truy vấn.

```text
Tài liệu -> chia đoạn -> embedding model -> vectors + ID + metadata
                                            |
                                            v
                                   Pinecone index/namespace
                                            ^
                                            |
Câu hỏi -> embedding model -> query vector -> tìm vector tương tự
                                            |
                                            v
                       kết quả -> ứng dụng search / gợi ý / RAG
```

- Ví dụ ứng dụng: semantic search, chatbot, recommendation và các hệ thống GenAI.
- Pinecone lưu trữ, lập chỉ mục và phục vụ truy vấn; trong ví dụ của khóa học, **embedding được tạo trước ở bên ngoài**. Không nhầm vector database với embedding model hoặc LLM.
- Trong RAG, các đoạn tìm được thường được đưa vào prompt làm context để LLM trả lời; Pinecone không tự bảo đảm câu trả lời chính xác.
- Semantic similarity là tương đồng trong không gian embedding, không đồng nghĩa với đúng sự thật, cùng từ khóa hay có quyền truy cập.

### Các thuật ngữ cần nhớ

| Thuật ngữ | Ý nghĩa |
|---|---|
| Embedding | Vector số do model tạo để biểu diễn dữ liệu trong một không gian đặc trưng. |
| Dimension | Số phần tử trong vector; ví dụ 1.536 chiều nghĩa là có đúng 1.536 số. |
| Index | Đơn vị lưu trữ và phục vụ truy vấn; được cấu hình theo loại dữ liệu, dimension, metric và môi trường triển khai phù hợp. |
| Record | Đơn vị chứa ID, vector và metadata tùy chọn trong Vectors API. |
| Namespace | Phân vùng logic bên trong index; thao tác thông thường nhắm vào một namespace. |
| Metadata | Thuộc tính đi kèm record, ví dụ nguồn, loại tài liệu, năm, tenant hoặc phiên bản. |
| Upsert | Insert nếu ID chưa tồn tại trong namespace; ghi đè record nếu ID đã tồn tại. |
| Similarity metric | Quy tắc tính độ gần/độ giống của các vector, như cosine, dot product hoặc Euclidean. |

## 3. Index và các quyết định thiết kế

### 3.1. Index là gì?

Index lưu các record và phục vụ truy vấn, cùng các thao tác trên vector. Có thể tạo nhiều index cho các dataset hoặc cấu hình khác nhau. Có thể hình dung **index như ngăn tủ hồ sơ**, record là hồ sơ trong ngăn; namespace chia nhỏ ngăn đó.

Với dense vector index trong khóa học, cần đặc biệt quan tâm:

1. **Tên index**: định danh tài nguyên trong project.
2. **Dimension**: phải bằng số chiều embedding của model. `1536` chỉ là ví dụ của khóa học, không phải con số bắt buộc của Pinecone.
3. **Metric**: chọn theo khuyến nghị của embedding model và mục tiêu tìm kiếm. Ví dụ trong slide dùng `cosine`.
4. **Cloud và region**: ảnh hưởng vị trí dữ liệu, độ trễ, tính sẵn có, tuân thủ và chi phí. Các lựa chọn phụ thuộc gói và thời điểm.
5. **Loại triển khai**: bài học tập trung vào serverless.

> **Cùng dimension chưa đủ để trộn vector.** Hai model hoặc hai phiên bản model có thể cùng tạo vector 1.536 chiều nhưng thuộc các không gian khác nhau. Query và tài liệu cần được nhúng bằng model/cấu hình tương thích, bao gồm cả cách model phân biệt input query và document nếu có.

### 3.2. Serverless và pod-based

| Tiêu chí | Serverless | Pod-based |
|---|---|---|
| Quản lý tài nguyên | Dịch vụ tự quản lý và tự scale theo nhu cầu. | Chọn một hoặc nhiều pod với cấu hình tài nguyên định sẵn. |
| Vận hành | Không cần trực tiếp quản lý pod. | Loại và số pod liên quan đến capacity, latency, throughput. |
| Lưu trữ | Bài học mô tả dữ liệu trên cloud object/blob storage. | Theo kiến trúc và cấu hình pod của dịch vụ. |
| Chi phí | Bài học cho biết thường thấp hơn trong nhiều trường hợp; không phải luôn luôn. | Phụ thuộc loại/số pod và thời gian sử dụng. |

**Khi phỏng vấn:** không đồng nhất “serverless” với miễn phí, không có giới hạn hoặc độ trễ bằng 0. So sánh bằng workload thực tế: lượng dữ liệu, tần suất ingest/query, latency mục tiêu, region, hạn mức và biểu giá hiện hành. Tính khả dụng của pod, region và gói dịch vụ có thể thay đổi.

### 3.3. Similarity metric — mở rộng

- **Cosine similarity:** đo góc giữa các vector; không phụ thuộc độ lớn của vector khác 0. Thường dùng khi model khuyến nghị cosine.
- **Dot product:** tích vô hướng; chịu ảnh hưởng của cả hướng và độ lớn.
- **Euclidean distance:** khoảng cách hình học; khoảng cách nhỏ hơn thường biểu thị gần nhau hơn.

Với vector đã chuẩn hóa L2, cosine và dot product cho cùng thứ tự xếp hạng; không mặc định điều này khi vector chưa chuẩn hóa. Không so sánh trực tiếp score giữa các model, metric hoặc index khác nhau như thể có chung thang đo.

## 4. Quản lý index, namespace và quyền

### 4.1. Vòng đời index

1. Tạo tài khoản/project và API key; cấp quyền theo nhu cầu.
2. Khởi tạo client và tạo index với cấu hình phù hợp.
3. Kiểm tra danh sách/cấu hình và chờ trạng thái **ready**: tạo index là thao tác bất đồng bộ.
4. Kết nối đúng index/host để ingest và truy vấn.
5. Dùng thống kê để theo dõi dimension, namespace và số record.
6. Chỉ xóa index khi chắc chắn không còn sử dụng.

**Lỗi 404:** tên index sai, index chưa tồn tại, hoặc kết nối nhầm project/tài nguyên. Không tự suy ra nguyên nhân duy nhất từ mã lỗi: kiểm tra tên, project, cấu hình client và thông báo trả về.

**Control plane và data plane — mở rộng:** tạo/liệt kê/mô tả/xóa index là các thao tác quản lý tài nguyên; upsert và truy vấn là thao tác trên dữ liệu của index. Ở production, dùng index host theo hướng dẫn SDK để tránh phụ thuộc lookup theo tên cho từng thao tác.

### 4.2. Namespace

Namespace là phân vùng logic **bên trong một index**, dùng để:

- Tách dataset, nhóm dữ liệu, phiên bản hoặc tenant.
- Giới hạn phạm vi query và các thao tác dữ liệu vào namespace được chỉ định.
- Tổ chức dữ liệu khi các nhóm có cùng cấu hình index.

Ví dụ: `tenant-a` và `tenant-b` cùng dùng một index nhưng truy vấn vào namespace riêng. Cùng ID trong hai namespace là hai record khác nhau. Nếu thiếu namespace hoặc truyền sai, dữ liệu/truy vấn có thể đi vào phạm vi không mong muốn; hãy truyền rõ ràng.

**Không nhầm namespace với cơ chế xác thực người dùng:** backend phải xác thực, phân quyền và tự ánh xạ user/tenant sang namespace được phép. Không tin namespace do client cung cấp. Yêu cầu cách ly mạnh hơn, khác cấu hình, khu vực hoặc vòng đời có thể cần index/project riêng; đánh giá quyền và chính sách của hệ thống.

### 4.3. Organization và project

Mô hình khái niệm của bài học:

```text
Organization -> Project -> Index -> Namespace -> Record
```

Organization quản lý khía cạnh như người dùng, quyền và billing; project chứa các index. Bài học phân biệt **organization owner** có quyền quản trị toàn tổ chức và **organization user** có quyền cấp tổ chức hạn chế, được mời vào các project. Bài học mô tả user được giao project owner; **không mặc định mọi người dùng được mời đều là owner** trong hệ thống thực tế: vai trò/permission và cách cấp quyền có thể thay đổi theo phiên bản, gói và cấu hình. Luôn kiểm tra RBAC hiện hành và áp dụng least privilege.

### 4.4. Xóa index

Xóa index cũng xóa dữ liệu bên trong và là thao tác phá hủy. Trước khi xóa cần xác nhận đúng project/index, kiểm tra ứng dụng phụ thuộc, sao lưu/khả năng khôi phục, và cơ chế deletion protection nếu có. `delete index` không tương đương xóa một record hay một namespace.

## 5. Vector ingestion

### 5.1. Dạng record của khóa học

Với Vectors API, mỗi record có ID và `values`; `metadata` là tùy chọn:

```python
records = [
    {
        "id": "article-42-chunk-0",
        "values": [0.12, -0.07, 0.31],
        "metadata": {
            "source": "article-42",
            "category": "productivity",
            "year": 2020,
        },
    },
]
```

Ví dụ chỉ có **3 chiều** để dễ đọc, nên chỉ dùng với index có dimension bằng 3. Đây là số minh họa, không phải embedding có ý nghĩa ngữ nghĩa. Không copy `...` trong slide thành dữ liệu thực.

- **ID:** chuỗi định danh record trong namespace; nên ổn định và có thể truy vết về document/chunk.
- **Values:** danh sách số tạo bởi embedding model; số phần tử phải đúng dimension index.
- **Metadata:** từ điển thuộc tính hỗ trợ truy vết và lọc. Chỉ dùng kiểu dữ liệu và giới hạn được API hiện hành hỗ trợ; tránh đưa bí mật hoặc dữ liệu cá nhân không cần thiết vào metadata.

### 5.2. Kiểm tra dimension

```python
expected_dimension = 1536  # Phải khớp cấu hình index và output của model.
if not records:
    raise ValueError("Danh sách record rỗng")

wrong_ids = [
    record["id"]
    for record in records
    if len(record["values"]) != expected_dimension
]
if wrong_ids:
    raise ValueError(f"Sai dimension cho record: {wrong_ids}")
```

Bài học dùng `all(len(v["values"]) == 1536 for v in vectors)`. Lưu ý `all(...)` trên danh sách rỗng trả về `True`, nên cần kiểm tra rỗng riêng nếu yêu cầu phải có dữ liệu. Kiểm tra dimension chỉ bắt lỗi hình dạng; nó **không** chứng minh vector đến từ đúng model, chứa giá trị hợp lệ hay có chất lượng tốt. Vector sai dimension có thể bị API từ chối, ví dụ lỗi 400 trong slide.

### 5.3. Upsert: insert hoặc ghi đè

Trong cùng namespace:

- ID mới -> thêm record.
- ID đã tồn tại -> **ghi đè toàn bộ record**, không chỉ những trường được gửi lại.
- Muốn sửa một phần vector hoặc metadata, dùng thao tác update thích hợp thay vì giả định upsert tự merge.

Ví dụ gửi lại ID cũ mà bỏ `metadata` có thể làm mất metadata cũ. Thiết kế ID ổn định giúp retry cùng payload không tạo thêm record, nhưng retry payload cũ sau một bản cập nhật mới có thể ghi đè dữ liệu mới. Cần quản lý version/order và xử lý lỗi theo yêu cầu ứng dụng.

### 5.4. Metadata và filtering

Ví dụ metadata: `{"genre": "productivity", "year": 2020}`. Ứng dụng có thể kết hợp vector similarity với điều kiện metadata, chẳng hạn chỉ tìm tài liệu thuộc một category hoặc một năm cụ thể.

Metadata giúp thu hẹp tập kết quả theo điều kiện nghiệp vụ; **không bảo đảm mọi truy vấn đều nhanh hơn** — latency/cost phụ thuộc bộ lọc, phân bố dữ liệu và cách hệ thống thực thi. Filter cũng không thay thế authorization. Cần thiết kế trường nhất quán và cập nhật metadata khi dữ liệu nguồn thay đổi.

### 5.5. Xác nhận dữ liệu và tính nhất quán

`describe_index_stats()` cho biết dimension, số vector tổng và theo namespace, cùng các trường thống kê khác tùy cấu hình/API. Bài học cho biết số lượng có thể chưa cập nhật ngay sau upsert: **đừng coi số đếm tức thời là bằng chứng chắc chắn rằng request thất bại**. Cần kiểm tra response, sau đó xác minh record/truy vấn với retry có giới hạn và timeout phù hợp.

Trong slide, `index_fullness: 0.0` được giải thích là 10 vector quá ít so với capacity. Đối chiếu tài liệu hiện hành: với serverless on-demand, fullness thường bằng 0 do tài nguyên tự scale; **không suy ra phần trăm dung lượng thực hay số vector từ giá trị này**. Chỉ số này có ý nghĩa khác đối với pod hoặc dedicated read capacity.

## 6. Ví dụ thực hành theo khóa học — Vectors API

Ví dụ dưới đây dùng dense **legacy vector index**, theo kiểu `Pinecone` / `ServerlessSpec` của slide, không dùng `pinecone.init(...)` trong file summary cũ. Nó tạo tài nguyên thật và có thể phát sinh chi phí. Cần chọn tên index duy nhất phù hợp quy tắc hiện hành và region được gói tài khoản hỗ trợ.

```bash
pip install pinecone
export PINECONE_API_KEY="YOUR_API_KEY"
```

Không commit key, hard-code key vào mã nguồn hoặc ghi key vào log. Trong production dùng secret manager và cơ chế cấp/thu hồi key phù hợp.

```python
import os
import time

from pinecone import Pinecone, ServerlessSpec

INDEX_NAME = "interview-demo-dense"
NAMESPACE = "demo"
DIMENSION = 3  # Chỉ dành cho vector giả lập trong ví dụ.

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

if not pc.has_index(INDEX_NAME):
    pc.create_index(
        name=INDEX_NAME,
        vector_type="dense",
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

deadline = time.monotonic() + 120
while not pc.describe_index(INDEX_NAME).status.ready:
    if time.monotonic() >= deadline:
        raise TimeoutError(f"Index {INDEX_NAME!r} chưa sẵn sàng")
    time.sleep(2)

description = pc.describe_index(INDEX_NAME)
if description.dimension != DIMENSION or description.metric != "cosine":
    raise ValueError("Index hiện có không khớp dimension hoặc metric mong muốn")

index = pc.Index(INDEX_NAME)
records = [
    {
        "id": "doc-1-chunk-0",
        "values": [0.1, 0.2, 0.3],
        "metadata": {"source": "doc-1", "category": "ai", "year": 2024},
    },
    {
        "id": "doc-2-chunk-0",
        "values": [0.3, 0.1, 0.2],
        "metadata": {"source": "doc-2", "category": "search", "year": 2025},
    },
]

if not records or not all(len(r["values"]) == DIMENSION for r in records):
    raise ValueError("Records rỗng hoặc vector sai dimension")

response = index.upsert(vectors=records, namespace=NAMESPACE)
print("Upsert response:", response)
print("Index stats (có thể chưa cập nhật ngay):", index.describe_index_stats())
```

**Cần kiểm tra thêm khi tái sử dụng index:** loại index/API, model, cloud, region và các yêu cầu môi trường; ví dụ chỉ kiểm tra dimension và metric. Hai vector ở đây là dữ liệu giả lập, không thể dùng để đánh giá semantic search. Kiểu SDK, region, giới hạn và API có thể thay đổi theo phiên bản; xem tài liệu chính thức trước khi chạy.

Các lệnh quản trị trong khóa học:

```python
print(pc.list_indexes())              # Liệt kê index trong project.
index = pc.Index(INDEX_NAME)         # Đối tượng thao tác trên index.
print(index.describe_index_stats())  # Thống kê; có thể cập nhật trễ.

# NGUY HIỂM: xóa index và toàn bộ dữ liệu của nó.
# pc.delete_index(INDEX_NAME)
```

## 7. Những lỗi và trade-off thường gặp

| Tình huống | Nguyên nhân / cách xử lý |
|---|---|
| Sai dimension | Đọc dimension thật của model và index; kiểm tra mọi vector trước khi upsert. Không tự cắt/nối vector chỉ để hết lỗi. |
| Dimension đúng nhưng kết quả kém | Kiểm tra model và version, preprocessing, query/document encoding, metric, dữ liệu, chất lượng chunk và đánh giá retrieval. |
| Lỗi 404 khi kết nối | Kiểm tra tên, project, host và việc index đã được tạo; đọc chi tiết lỗi. |
| Index vừa tạo chưa nhận dữ liệu | Chờ `status.ready`, có timeout; không giả định tạo xong là sẵn sàng ngay. |
| Upsert thành công nhưng count chưa tăng | Thống kê có thể cập nhật trễ; hoặc ID đã tồn tại nên bị ghi đè, không tăng số record. Kiểm tra namespace, response và record. |
| Mất metadata sau upsert | Upsert ghi đè toàn record. Gửi đầy đủ record hoặc dùng update khi muốn sửa một phần. |
| Truy vấn nhầm dữ liệu tenant | Kiểm tra namespace và quyền phía backend; không tin tenant/namespace từ client. |
| `index_fullness` bằng 0 | Với serverless on-demand, đây không phải bằng chứng index trống; kiểm tra vector count và cấu hình capacity. |
| Chi phí hoặc latency cao | Đo workload thực tế; xem lại model, dimension, region, kích thước dữ liệu, cách ingest/query, gói dịch vụ và giá hiện hành. |
| Đổi embedding model | Lập kế hoạch re-embed và reindex; tách phiên bản, kiểm thử retrieval, chuyển traffic và rollback. Nếu dimension/metric không tương thích cần index phù hợp mới. |

### Checklist production — mở rộng

- Chốt embedding model/version, dimension, metric và chiến lược chunking; theo dõi chất lượng retrieval bằng tập câu hỏi có đáp án.
- ID ổn định theo document/chunk; có chiến lược xóa chunk cũ khi tài liệu thay đổi.
- Metadata nhất quán, đủ truy vết, không chứa bí mật; kiểm tra quyền truy cập độc lập với filter.
- Phân quyền project/API key tối thiểu; backend xác định namespace; bảo vệ key.
- Ghi log/metrics cho lỗi, độ trễ, số lượng record và ingestion; retry có giới hạn, backoff và xử lý lỗi thực sự.
- Với ingestion lớn, dùng batch theo giới hạn API hiện hành; đo throughput và kiểm tra phần thất bại. Không giả định một con số batch cố định áp dụng cho mọi phiên bản.
- Xác minh tính sẵn sàng và độ trễ cập nhật; kiểm tra kết quả sau ingest thay vì chỉ dựa vào một lần đọc stats.
- Cân nhắc region, latency, chi phí, lưu trữ, backup/khôi phục và deletion protection.

## 8. API của khóa học và API hiện hành

| Khía cạnh | Khóa học: legacy Vectors API | Tài liệu hiện hành: Documents API |
|---|---|---|
| Cấu trúc dữ liệu | Record với `id`, `values`, `metadata`. | Document với `_id` và các field theo schema; field ngoài schema được lưu như metadata theo tài liệu. |
| Vector tự tạo | `values` trong vector record. | Field kiểu `dense_vector` hoặc `sparse_vector` khai báo trong schema. |
| Ghi dữ liệu | `index.upsert(vectors=..., namespace=...)`. | `index.documents.upsert(documents=..., namespace=...)`. |
| Tạo index | `create_index(...)` với dimension, metric và spec. | Khai báo schema và tạo document index theo SDK/tài liệu hiện hành. |
| Khuyến nghị | Hữu ích khi học khóa này hoặc bảo trì index cũ. | Pinecone khuyến nghị cho dự án mới tại thời điểm đối chiếu. |

Documents API có thể dùng vector do ứng dụng tự tạo hoặc integrated embedding tùy schema. Ví dụ sau minh họa **hình dạng API**, không phải đoạn độc lập: `pc`, `index` và `embedding` phải được tạo trước, embedding phải có đúng 1.536 chiều và tương thích metric.

```python
from pinecone import SchemaBuilder

schema = (
    SchemaBuilder()
    .add_dense_vector_field("embedding", dimension=1536, metric="cosine")
    .build()
)
# Tạo document index bằng pc.indexes.create(name=..., schema=schema),
# chờ ready rồi lấy index. Kiểm tra gói, region và phiên bản SDK.
index.documents.upsert(
    namespace="demo",
    documents=[
        {
            "_id": "doc-1-chunk-0",
            "embedding": embedding,
            "source": "doc-1",
            "category": "ai",
        }
    ],
)
```

Không giả định đổi tên hàm là đủ để chuyển index cũ: schema, định dạng dữ liệu, phiên bản SDK và migration phải theo hướng dẫn Pinecone. File `Summary.txt` đầu tiên dùng `pinecone.init` và `provider`; đây là cú pháp cũ/không nhất quán với slide dùng `Pinecone(...)` và `ServerlessSpec(cloud=...)`.

## 9. Câu hỏi phỏng vấn và câu trả lời mẫu

**1. Pinecone là gì?**  
Một dịch vụ dữ liệu được quản lý, hỗ trợ lưu trữ và truy vấn theo vector similarity, dùng làm thành phần retrieval cho semantic search, recommendation, chatbot hoặc RAG. Nó không thay thế embedding model hay LLM.

**2. Index khác namespace thế nào?**  
Index là tài nguyên lưu trữ/truy vấn với cấu hình index; namespace là phân vùng dữ liệu bên trong index. Dùng namespace để tách nhóm dữ liệu cùng cấu hình; cân nhắc index riêng khi cấu hình, cách ly, vùng hoặc vòng đời khác nhau.

**3. Chọn dimension ra sao?**  
Theo output thực tế của embedding model/cấu hình. Vector ingest và query phải khớp dimension của index. `1536` là ví dụ, không phải quy tắc chung.

**4. Hai model cùng output 1.536 chiều có dùng chung được không?**  
Không nên mặc định. Chúng có thể nằm trong các không gian khác nhau; phải bảo đảm model và phương pháp encode document/query tương thích, và kiểm chứng bằng evaluation.

**5. Upsert khác insert thế nào?**  
Upsert thêm nếu ID chưa có và ghi đè toàn record nếu đã có trong cùng namespace. Insert thuần thường chỉ thêm record mới và có thể báo lỗi khi trùng, tùy hệ thống.

**6. Làm sao cập nhật một trường metadata mà không mất các trường khác?**  
Dùng thao tác update từng phần được hỗ trợ, hoặc đọc/ghép và upsert lại toàn record với kiểm soát cạnh tranh phù hợp; không giả định upsert tự merge.

**7. Sao upsert xong stats chưa đổi?**  
Stats có thể cập nhật bất đồng bộ, ID có thể đã tồn tại, hoặc đang nhìn nhầm namespace/index. Kiểm tra response, namespace, ID và xác minh lại có timeout.

**8. Metadata có tác dụng gì?**  
Lưu ngữ cảnh và thuộc tính dùng để filter kết quả, truy vết nguồn hoặc áp dụng điều kiện nghiệp vụ. Filter không thay thế phân quyền.

**9. Serverless luôn rẻ hơn pod-based không?**  
Không. Serverless giảm việc quản lý tài nguyên và có thể tiết kiệm cho nhiều workload; cần so sánh biểu giá, usage, hiệu năng và yêu cầu thực tế.

**10. Có nên dùng cùng ID cho hai tenant?**  
Có thể nếu hai record nằm ở hai namespace khác nhau; ID phải duy nhất trong phạm vi namespace. Backend vẫn phải chọn đúng namespace theo quyền của tenant.

**11. `index_fullness = 0` có nghĩa index rỗng?**  
Không. Đặc biệt với serverless on-demand, chỉ số này thường là 0. Xem count theo namespace và trạng thái cập nhật.

**12. Điều gì xảy ra khi xóa index?**  
Index và toàn bộ record trong đó bị xóa. Cần kiểm tra phụ thuộc, quyền, backup và cơ chế bảo vệ trước khi thao tác.

**13. Vì sao ingest được nhưng query vẫn trả kết quả kém?**  
Có thể sai model/metric, query và document encode không tương thích, chunking kém, filter sai, dữ liệu nguồn kém hoặc index chưa cập nhật. Kiểm tra bằng tập đánh giá retrieval thay vì chỉ nhìn count.

**14. Khi nào dùng Documents API thay cho ví dụ khóa học?**  
Với dự án mới, bắt đầu từ tài liệu Documents API hiện hành; khai báo schema phù hợp và dùng document upsert/search. Với hệ thống cũ, xác định loại index và lên kế hoạch migration thay vì trộn API.

**15. Trình bày một pipeline từ tài liệu đến RAG?**  
Làm sạch và chia tài liệu thành chunk; tạo embedding; gắn ID và metadata; upsert vào index/namespace; embed câu hỏi tương thích; tìm các chunk liên quan, kiểm tra quyền, rồi đưa context vào prompt cho LLM. Đánh giá retrieval và câu trả lời riêng biệt.

## 10. Tóm tắt 60 giây

> Pinecone là dịch vụ dữ liệu hỗ trợ vector search. Tôi chọn index theo embedding model, dimension, metric và yêu cầu triển khai; chia dữ liệu bằng namespace và bảo vệ tenant bằng authorization ở backend. Mỗi record của Vectors API gồm ID, vector và metadata. Upsert thêm record mới hoặc ghi đè toàn bộ record cùng ID trong namespace. Tôi kiểm tra dimension và tính tương thích model, chờ index ready, theo dõi kết quả ingest và tính nhất quán thay vì chỉ nhìn stats ngay lập tức. Khi làm dự án mới, tôi kiểm tra Documents API hiện hành và không trộn nó với ví dụ Vectors API cũ.

## 11. Nguồn

### Tài liệu trong thư mục

- [Introduction to Pinecone indexes — Summary](./1.Introduction%20to%20Pinecone%20indexes/Summary.txt), [Transcript](./1.Introduction%20to%20Pinecone%20indexes/Transcript.txt), [slides](./1.Introduction%20to%20Pinecone%20indexes/chapter1.pdf).
- [Managing indexes — Summary](./2.Managing%20indexes/Summary.txt), [Transcript](./2.Managing%20indexes/Transcript.txt), [slides](./2.Managing%20indexes/chapter1%20%281%29.pdf).
- [Vector ingestion — Summary](./3.Vector%20ingestion/Summary.txt), [Transcript](./3.Vector%20ingestion/Transcript.txt), [slides](./3.Vector%20ingestion/chapter1.pdf).

### Đối chiếu Pinecone

- [Create a legacy vector index](https://docs.pinecone.io/guides/legacy/vectors-api/create-a-vector-index)
- [Upsert vectors into a legacy vector index](https://docs.pinecone.io/guides/legacy/vectors-api/upsert-vectors)
- [Bring your own vectors — Documents API](https://docs.pinecone.io/guides/search/bring-your-own-vectors)
- [Upsert data — Documents API](https://docs.pinecone.io/guides/data/upsert-data)
- [Get index stats](https://docs.pinecone.io/reference/api/latest/data-plane/describeindexstats)
- [Pinecone quickstart](https://docs.pinecone.io/guides/get-started/quickstart)
