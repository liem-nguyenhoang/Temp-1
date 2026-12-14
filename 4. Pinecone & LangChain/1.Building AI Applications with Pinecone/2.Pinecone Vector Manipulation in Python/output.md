# Ôn phỏng vấn AI Engineer: Pinecone Vector Manipulation in Python

Tài liệu tổng hợp bốn bài trong thư mục: **retrieving**, **querying**, **metadata filtering**, **updating và deleting vectors**. Phần mở rộng giúp trả lời phỏng vấn và vận hành thực tế; không nên nhầm mọi nội dung mở rộng là nội dung được giảng trực tiếp trong khóa.

> **Phạm vi và phiên bản:** Khóa học dùng Python **Vectors API** với index chứa vector do ứng dụng cung cấp. Theo tài liệu Pinecone được đối chiếu ngày 14/12/2026, đây là API cho *legacy vector index*; dự án mới được khuyến nghị dùng **Documents API**. Hai loại index/API không thể hoán đổi chỉ bằng cách đổi tên hàm. Kiểm tra tài liệu, phiên bản SDK và loại index trước khi triển khai.

## 1. Bản đồ kiến thức và nguồn

| Bài | Câu hỏi chính | Nguồn trong thư mục |
|---|---|---|
| 1. Retrieving vectors | Khi biết ID, lấy chính xác record như thế nào? | [Transcript](<1.Retrieving vectors/Transcript.txt>), [Summary](<1.Retrieving vectors/Summary.txt>), [slide trang 1–8](<1.Retrieving vectors/chapter2.pdf>) |
| 2. Querying vectors | Tìm record tương tự vector đầu vào và diễn giải score ra sao? | [Transcript](<2.Querying vectors/Transcript.txt>), [Summary](<2.Querying vectors/Summary.txt>), [slide trang 9–18](<2.Querying vectors/chapter2 (1).pdf>) |
| 3. Metadata filtering | Giới hạn các record đủ điều kiện khi tìm kiếm thế nào? | [Transcript](<3.Metadata filtering/Transcript.txt>), [Summary](<3.Metadata filtering/Summary.txt>), [slide trang 19–24](<3.Metadata filtering/chapter2.pdf>) |
| 4. Updating and deleting vectors | Thay đổi vector/metadata và xóa đúng phạm vi như thế nào? | [Transcript](<4.Updating and deleting vectors/Transcript.txt>), [Summary](<4.Updating and deleting vectors/Summary.txt>), [slide trang 25–36](<4.Updating and deleting vectors/chapter2 (1).pdf>) |

Bốn PDF trong thư mục có cùng nội dung, gồm 36 trang. Một số ví dụ trong summary/slide sai tên tham số hoặc khác tài liệu hiện tại; các điểm này được chỉ rõ bên dưới.

### Tóm tắt 30 giây

- **Fetch theo ID** lấy record đã biết trong một namespace; **query** xếp hạng những record gần vector đầu vào theo metric của index.
- Query cần vector đúng **dimension**, cùng không gian embedding với dữ liệu index và `top_k`; dùng `include_metadata=True` khi cần trả metadata.
- Metadata filter áp dụng điều kiện có cấu trúc như năm, loại tài liệu hoặc quyền truy cập; chất lượng metadata và scope namespace ảnh hưởng trực tiếp kết quả.
- `update(..., values=..., set_metadata=...)` cập nhật vector và/hoặc metadata; `delete` có thể xóa theo ID, filter hoặc toàn bộ record trong một namespace.
- Đọc có chi phí **read units (RU)**, ghi/xóa có **write units (WU)**; chi phí và giới hạn cần đối chiếu tài liệu hiện hành.
- Index có **eventual consistency**: sau ghi/xóa, kết quả đọc hoặc tìm kiếm có thể chưa phản ánh thay đổi ngay.

## 2. Mô hình dữ liệu

Một record vector trong bài học gồm:

```text
index
  └── namespace: "movies"
        └── ID: "movie-001"
              ├── values: [0.12, -0.05, 0.30, ...]
              └── metadata: {"genre": "documentary", "year": 2020}
```

| Thành phần | Vai trò |
|---|---|
| Index | Cấu trúc lưu và tìm kiếm; cấu hình bao gồm dimension và distance metric. |
| Namespace | Phân vùng logic của index; thao tác phải nhắm đúng namespace. |
| ID | Định danh record trong namespace; cần để fetch, update hoặc delete trực tiếp. |
| Vector values | Biểu diễn số của dữ liệu. Query vector và record vector phải khớp dimension của index. |
| Metadata | Các thuộc tính có cấu trúc đi kèm record; có thể dùng trong filter và trả về cùng kết quả. |

Dimension bằng nhau là **điều kiện cần, không đủ**: vector từ hai embedding model khác nhau có thể cùng dimension nhưng không cùng không gian ngữ nghĩa. Cần duy trì model, phiên bản, cách tiền xử lý và loại embedding phù hợp giữa lúc lập chỉ mục và lúc query, theo hướng dẫn của model.

## 3. Fetch: truy xuất khi đã biết ID

**Fetch** trả record theo ID chính xác, không xếp hạng độ tương tự. Ví dụ: kiểm tra một record vừa ingest, xem metadata hoặc lấy vector để debug.

```python
response = index.fetch(
    ids=["movie-001", "movie-002"],
    namespace="movies",
)

for record_id, record in response.vectors.items():
    print(record_id, record.values, record.metadata)

missing_ids = {"movie-001", "movie-002"} - set(response.vectors)
print("IDs không có trong response:", missing_ids)
```

Trong response, `vectors` là mapping từ ID đến record; còn có `namespace` và thông tin `usage` tùy SDK/API. Không nên giả định mọi ID yêu cầu đều có trong kết quả hoặc vị trí kết quả tương ứng thứ tự ID. Nếu thiếu, kiểm tra ID, namespace, thời điểm ghi và quyền truy cập; thiếu record không mặc nhiên chứng minh đã bị xóa vĩnh viễn.

**Analogy:** fetch giống tra sách theo ISBN; query giống tìm sách có nội dung tương tự một cuốn sách.

**Cập nhật API:** Bài học chỉ minh họa `fetch(ids=...)`. Tài liệu Vectors API hiện tại còn mô tả `fetch_by_metadata` để lấy record theo điều kiện metadata, có pagination. Nó vẫn không phải vector-similarity query. Documents API cũng có cách fetch riêng theo ID hoặc filter.

## 4. Query: tìm kiếm tương tự

### 4.1 Luồng dữ liệu

```text
Text người dùng
  → embedding model tương thích
  → query vector
  → query(namespace, top_k, optional filter)
  → matches: ID + score + metadata/values nếu yêu cầu
  → hiển thị kết quả hoặc đưa context vào RAG
```

Trong chatbot RAG, embedding biến câu hỏi thành query vector; kết quả liên quan có thể được đưa vào prompt làm context. Query **không tự sinh câu trả lời** và cũng không bảo đảm record trả về đúng sự thật hoặc được phép cung cấp cho người dùng.

### 4.2 Ví dụ Vectors API

Các snippet sử dụng `index` đã kết nối tới **legacy vector index**, namespace `movies` đã có dữ liệu. Ví dụ ba chiều chỉ chạy với index dimension 3; vector minh họa không đại diện cho embedding ngữ nghĩa thực tế.

```python
query_vector = [0.12, -0.05, 0.30]

results = index.query(
    namespace="movies",
    vector=query_vector,
    top_k=3,
    include_metadata=True,
    include_values=False,
)

for match in results.matches:
    print(match.id, match.score, match.metadata)
```

- `top_k=3`: yêu cầu tối đa ba matches phù hợp, không cam kết sẽ có đủ ba record.
- `score`: phụ thuộc metric của index; dùng để xếp hạng, **không mặc định là xác suất** hay phần trăm đúng.
- `include_metadata=True`: lấy metadata cần dùng làm context, provenance hoặc kiểm tra filter. Tên đúng là **số ít** `include_metadata`, không phải `include_metadatas` như transcript, summary và slide bài 3.
- `include_values=True`: trả thêm vector values; thường không cần trong RAG và có thể làm response lớn hơn, tăng latency. Mặc định không trả values.
- Query một namespace; chọn nhầm namespace có thể cho kết quả rỗng dù ID/vector tồn tại ở nơi khác.
- Vectors API cũng hỗ trợ query bằng `id` của một vector đã lưu thay cho `vector`; hai lựa chọn loại trừ nhau. Không nhầm query bằng ID để tìm **các vector tương tự** với fetch để lấy **chính record đó**.

### 4.3 Metric: cosine, dot product, Euclidean

Với hai vector khác vector zero, \(x, y \in \mathbb{R}^d\):

| Metric | Công thức | Trực giác |
|---|---|---|
| Cosine similarity | \(x \cdot y / (\|x\|\|y\|)\) | So sánh hướng, bỏ qua độ lớn; giá trị lớn hơn nghĩa là hướng gần hơn. Không xác định về mặt toán học với vector zero. |
| Dot product | \(x \cdot y = \sum_i x_i y_i\) | Phụ thuộc cả hướng lẫn độ lớn; giá trị lớn hơn nghĩa là dot product lớn hơn. |
| Euclidean distance | \(\|x-y\|_2 = \sqrt{\sum_i (x_i-y_i)^2}\) | Khoảng cách hình học; khoảng cách nhỏ hơn nghĩa là gần hơn. |

Nếu cả hai vector đã chuẩn hóa L2 về norm 1, cosine bằng dot product và bình phương khoảng cách Euclidean bằng `2 - 2 × cosine`; ba cách vì vậy cho cùng thứ tự lý tưởng. Đừng tự chuẩn hóa nếu model hoặc metric yêu cầu thông tin độ lớn.

Chọn metric theo **embedding model, mục tiêu và đánh giá thực nghiệm**, không chỉ vì phổ biến. Bài học cấu hình metric khi tạo index bằng `metric="cosine"`, `"euclidean"` hoặc `"dotproduct"`; muốn đổi metric cho dữ liệu đang phục vụ thì cần chiến lược tạo index mới và chuyển dữ liệu. Không suy diễn chiều so sánh của trường `score` cho mọi metric/API chỉ từ công thức khoảng cách: kiểm tra định nghĩa response của phiên bản đang dùng.

## 5. Metadata filtering

### 5.1 Ý tưởng và kiểu dữ liệu

Filter kết hợp điều kiện có cấu trúc với tìm kiếm tương tự: chỉ record thỏa điều kiện mới đủ điều kiện xuất hiện trong kết quả. Trong bài, metadata có thể là **string, number, boolean hoặc list of strings**, ví dụ:

```json
{
  "genre": "documentary",
  "year": 2020,
  "is_public": true,
  "regions": ["London", "Kent"]
}
```

Filter có thể giúp thu hẹp tập ứng viên về mặt logic và cải thiện độ liên quan; **không cam kết** latency hay RU luôn giảm. Cách thực thi và hiệu năng phụ thuộc hệ thống, phân bố dữ liệu và workload; phải đo thực tế.

### 5.2 Các toán tử quan trọng

| Toán tử | Ý nghĩa | Ví dụ điều kiện |
|---|---|---|
| `$eq`, `$ne` | Bằng, khác | `{"genre": {"$eq": "documentary"}}` |
| `$gt`, `$gte` | Lớn hơn, lớn hơn hoặc bằng; số | `{"year": {"$gte": 2020}}` |
| `$lt`, `$lte` | Nhỏ hơn, nhỏ hơn hoặc bằng; số | `{"year": {"$lt": 2025}}` |
| `$in`, `$nin` | Thuộc / không thuộc tập giá trị | `{"genre": {"$in": ["comedy", "documentary"]}}` |
| `$exists` | Có hoặc không có field | `{"year": {"$exists": true}}` |
| `$and`, `$or` | Kết hợp các mệnh đề | `{"$or": [{"year": 2020}, {"year": 2021}]}` |

Trong JSON, boolean viết `true`/`false`; trong dictionary Python viết `True`/`False`. Nhiều field ở cùng cấp được kết hợp AND; `{"year": 2020}` là cách viết tắt của equality. Với metadata dạng list of strings, equality/membership có thể khớp phần tử; không dùng một list trực tiếp làm giá trị equality. Kiểm tra docs về type, missing field và các toán tử được hỗ trợ bởi API đang dùng.

### 5.3 Ví dụ query có filter

```python
results = index.query(
    namespace="movies",
    vector=[0.12, -0.05, 0.30],
    top_k=5,
    filter={
        "$and": [
            {"genre": {"$eq": "documentary"}},
            {"year": {"$gt": 2019}},
            {"is_public": {"$eq": True}},
        ]
    },
    include_metadata=True,
)

for match in results.matches:
    print(match.id, match.score, match.metadata)
```

Kết quả phải thỏa **đồng thời** ba điều kiện; `year > 2019` không bao gồm 2019. Nếu query trả ít hơn `top_k`, một khả năng là không đủ record thỏa filter. Những nguyên nhân khác gồm namespace sai, metadata thiếu/sai kiểu hoặc dữ liệu chưa hiển thị.

**Bảo mật — mở rộng:** `tenant_id`, quyền truy cập và filter phải do backend xác định từ danh tính/authorization đáng tin cậy, không tin filter do client cung cấp. Namespace và filter hỗ trợ phạm vi truy xuất nhưng không thay thế xác thực, phân quyền, kiểm tra đầu ra và thiết kế cô lập phù hợp.

## 6. Update: giữ vector và metadata đồng bộ

Lý do cần update: nội dung nguồn thay đổi, metadata sai/cũ, hoặc quy tắc phân loại thay đổi. Index không tự biết tài liệu nguồn đã thay đổi.

```python
# Chỉ thay vector values; phải đúng dimension của index.
index.update(
    namespace="movies",
    id="movie-001",
    values=[0.20, -0.10, 0.40],
)

# Chỉ đặt các metadata field được chỉ định.
index.update(
    namespace="movies",
    id="movie-001",
    set_metadata={"genre": "comedy", "rating": 5},
)

# Có thể cập nhật cả hai trong cùng request.
index.update(
    namespace="movies",
    id="movie-001",
    values=[0.21, -0.11, 0.41],
    set_metadata={"genre": "thriller", "rating": 4},
)
```

- `set_metadata` ghi đè field được nêu và thêm field mới; các field không nêu, như `year`, được giữ nguyên. Chỉ đổi metadata không tự đổi vector.
- Trong slide, tham số cập nhật vector là **`values`**. Ví dụ `vector=` trong summary bài 4 không đúng với `index.update()` được minh họa.
- Nếu nội dung nguồn làm thay đổi ý nghĩa, cần tạo embedding mới từ nội dung mới và cập nhật cả vector lẫn thông tin liên quan. Đổi metadata mà để embedding cũ có thể tạo kết quả sai ngữ nghĩa.
- `update` là thay đổi một phần; `upsert` record cùng ID là thao tác thay thế toàn bộ record theo tài liệu Vectors API. Đừng giả định metadata bị bỏ sót trong upsert sẽ được giữ lại như update.
- Tài liệu hiện tại còn mô tả update metadata theo filter; đây là chức năng mở rộng ngoài ví dụ update theo ID trong khóa. Kiểm tra phiên bản và phạm vi ảnh hưởng trước khi chạy.

## 7. Delete: xóa đúng phạm vi

```python
# CẢNH BÁO: các lệnh sau là ví dụ phá hủy dữ liệu, không chạy trực tiếp
# trên dữ liệu thật. Mỗi lệnh thể hiện một lựa chọn xóa riêng.

# 1. Xóa các ID cụ thể.
index.delete(namespace="movies", ids=["movie-001", "movie-002"])

# 2. Xóa tất cả record khớp điều kiện trong namespace.
index.delete(
    namespace="movies",
    filter={"genre": {"$eq": "action"}},
)

# 3. Xóa mọi record trong namespace, không chỉ các record trong ví dụ.
index.delete(namespace="movies", delete_all=True)
```

| Cách xóa | Khi dùng | Rủi ro |
|---|---|---|
| Theo ID | Biết chính xác record | Sai ID hoặc namespace. |
| Theo metadata | Xóa theo nhóm, ví dụ nội dung đã hết hạn | Filter quá rộng, sai kiểu hoặc metadata sai. |
| `delete_all=True` | Làm trống namespace | Phạm vi phá hủy lớn; cần kiểm soát đặc biệt. |

**Đính chính quan trọng:** slide và transcript nói `delete_all` cũng xóa namespace. Tài liệu Vectors API hiện tại nói thao tác này xóa **record nhưng không xóa namespace**. Việc xóa chính namespace là thao tác riêng; phụ thuộc phiên bản API, không coi hai thao tác là một.

Trước khi xóa diện rộng: xác định index/namespace/môi trường, kiểm tra filter và tập ID bằng phương pháp phù hợp, có quyền phê duyệt và kế hoạch phục hồi. Sau đó kiểm tra theo cơ chế freshness; phản hồi thành công không đồng nghĩa mọi query đã phản ánh thay đổi tức thời. Xóa trên vector DB cũng không tự xóa bản gốc, cache hoặc bản sao ở hệ khác.

## 8. Chi phí, hiệu năng và tính nhất quán

### 8.1 Read units và write units

- **RU** đo tài nguyên cho read operations như fetch, query và list. **WU** liên quan tới các thao tác ghi, gồm upsert, update và delete.
- Theo tài liệu chi phí đối chiếu ngày 14/12/2026, fetch tính **1 RU cho mỗi 10 record thực sự fetch, làm tròn lên**, tối thiểu 1 RU/request: 10 record → 1 RU; 107 → 11 RU. ID không tồn tại hoặc lặp lại không làm tăng số RU fetch theo tài liệu này.
- Theo cùng tài liệu, query on-demand tính theo **kích thước namespace**, 1 RU/GB và tối thiểu 0,25 RU/query. Ví dụ namespace 10 GB → 10 RU/query theo mô hình được mô tả. Kích thước namespace chịu ảnh hưởng số lượng và kích thước record, dimension, metadata.
- Docs hiện tại nói `top_k`, `include_metadata` và `include_values` không ảnh hưởng **query RU** theo mô hình này; chúng vẫn có thể ảnh hưởng payload, egress, latency và tài nguyên downstream. Tính phí/giới hạn khác có thể áp dụng cho cấu hình khác, chẳng hạn Dedicated Read Nodes.
- Slide có ví dụ query dùng 5 RU và nói fetch 1 RU/10 record; đó không phải hằng số chung cho mọi query hay mọi hợp đồng. Đối chiếu [tài liệu chi phí](https://docs.pinecone.io/guides/cost/understand-cost) và [pricing](https://www.pinecone.io/pricing/) mới nhất trước khi ước lượng production.

### 8.2 Eventual consistency

Ghi hoặc xóa thành công có thể chưa xuất hiện ngay trong lần fetch/query tiếp theo. Trong kiểm thử, nếu có yêu cầu read-after-write, sử dụng cơ chế kiểm tra freshness phù hợp tài liệu và timeout/retry có giới hạn; không lặp vô hạn hoặc coi kết quả cũ tức thời là bằng chứng ghi thất bại. Thiết kế UX và SLA phù hợp với độ trễ cập nhật quan sát được.

### 8.3 Trade-off khi thiết kế retrieval

| Quyết định | Lợi ích | Đánh đổi/cách kiểm tra |
|---|---|---|
| Tăng `top_k` | Có thể tăng recall của context | Thêm nhiễu, token và latency downstream; đo recall và chất lượng trả lời. |
| Filter chặt hơn | Kết quả phù hợp điều kiện nghiệp vụ hơn | Có thể bỏ sót tài liệu hữu ích; đo riêng theo nhóm và quyền. |
| Trả metadata cần thiết | Lấy text, nguồn, version để trích dẫn | Payload lớn hơn; chỉ trả dữ liệu được phép dùng. |
| Trả vector values | Hữu ích khi debug hoặc xử lý vector tiếp | Payload và có thể cả latency tăng; tránh nếu không cần. |
| Chia namespace | Tách phạm vi dữ liệu | Cần routing đúng; việc tìm kiếm xuyên namespace đòi hỏi thiết kế/gộp kết quả phù hợp. |

Đánh giá với tập query có ground truth: **Recall@k**, precision@k hoặc MRR/nDCG phù hợp bài toán; theo dõi p50/p95 latency, chi phí, tỷ lệ rỗng và chất lượng câu trả lời có dẫn nguồn. Với ANN, có thể so sánh với exact nearest neighbors trên tập mẫu để đo recall; đừng giả định vector search luôn là exact search.

## 9. Các bẫy thường gặp khi phỏng vấn

1. **Fetch và query đều lấy dữ liệu, vậy giống nhau?** Không. Fetch theo định danh; query xếp hạng theo metric, có thể chỉ dùng ID làm điểm xuất phát.
2. **Cùng dimension là dùng được model bất kỳ?** Không. Cần cùng không gian embedding và pipeline tương thích.
3. **Score 0,8 nghĩa là 80% đúng?** Không. Score phụ thuộc metric/model và không tự được hiệu chuẩn thành xác suất.
4. **Filter sẽ luôn giảm RU?** Không. Với mô hình query RU được docs hiện tại mô tả, chi phí dựa trên kích thước namespace; hãy kiểm tra cấu hình và đo latency.
5. **Tăng `top_k` luôn giúp RAG tốt hơn?** Không. Recall có thể tăng nhưng context thừa làm tăng nhiễu và chi phí.
6. **Update metadata đồng nghĩa thay embedding?** Không. Nếu nội dung ngữ nghĩa đổi thì cần chủ động re-embed.
7. **Upsert giống patch metadata?** Không. Upsert thay toàn bộ record; update chỉ đổi những phần được chỉ định.
8. **Delete theo filter chỉ xóa một kết quả?** Không. Nó nhắm mọi record khớp filter trong namespace.
9. **Xóa xong query không còn thấy record ngay?** Không bảo đảm do eventual consistency.
10. **`delete_all` chắc chắn xóa namespace?** Không; tài liệu hiện tại phân biệt làm trống namespace với xóa namespace.
11. **Metadata filter là toàn bộ hệ thống authorization?** Không. Quyền phải được xác định và cưỡng chế ở backend, đồng thời xử lý toàn bộ đường truy cập dữ liệu.
12. **Lấy đủ `top_k` nghĩa là tìm được context hữu ích?** Không. Kết quả có thể kém liên quan; cần benchmark và chính sách ngưỡng/abstention dựa trên dữ liệu thực.

## 10. Câu hỏi phỏng vấn và câu trả lời mẫu

### 10.1 Hãy mô tả fetch, query và metadata filter

“Fetch theo ID để lấy record cụ thể trong namespace. Query dùng vector hoặc ID làm vector đầu vào, trả về tối đa `top_k` record tương tự theo metric của index. Metadata filter giới hạn record đủ điều kiện theo thuộc tính như loại tài liệu hay năm. Trong RAG tôi lấy metadata cần thiết để xây context và truy vết nguồn.”

### 10.2 Tại sao query trả về kết quả không liên quan?

“Tôi kiểm tra namespace, embedding model/version và dimension, tiền xử lý query/document, metric, dữ liệu nguồn và chunking; sau đó kiểm tra filter và metadata. Tôi dùng bộ câu hỏi có nhãn để đo retrieval, xem score distribution, thử `top_k` hoặc reranking và đánh giá riêng chất lượng context lẫn câu trả lời.”

### 10.3 Thiết kế cập nhật khi một tài liệu thay đổi?

“Tôi xác định document và các chunk bị ảnh hưởng bằng ID/metadata ổn định, tạo embedding mới cho nội dung thay đổi bằng pipeline tương thích, cập nhật hoặc upsert đúng semantics, xóa chunk cũ không còn dùng và kiểm tra freshness. Tôi lưu version để đối soát, có retry/idempotency phù hợp và không để bản cũ lọt vào kết quả sau thời gian chấp nhận được.”

### 10.4 Xử lý yêu cầu xóa dữ liệu một khách hàng?

“Backend xác thực yêu cầu, xác định tenant và phạm vi dữ liệu từ nguồn đáng tin cậy; kiểm tra chính xác namespace/ID/filter và chính sách khôi phục trước khi xóa. Sau đó tôi xác minh khi dữ liệu đã nhất quán, ghi audit phù hợp và điều phối xóa ở nguồn, cache, bản sao hoặc backup theo chính sách áp dụng. Không dùng filter client tùy ý hoặc `delete_all` nếu phạm vi chưa được xác minh.”

### 10.5 Chọn metric như thế nào?

“Tôi bắt đầu từ yêu cầu của embedding model, xem model có chuẩn hóa hay dùng độ lớn vector không, rồi benchmark trên dữ liệu và metric nghiệp vụ. Cosine và dot product tương đương về thứ hạng khi các vector đều chuẩn hóa L2; điều này không đúng tổng quát. Metric được cấu hình ở index, nên thay đổi cần kế hoạch tạo index và migration.”

## 11. Checklist trước buổi phỏng vấn

- [ ] Giải thích `index`, `namespace`, `ID`, vector, metadata và quan hệ giữa chúng.
- [ ] Viết được `fetch(ids=...)` và `query(vector=..., top_k=...)`; phân biệt với query bằng ID.
- [ ] Nêu đúng `include_metadata`, `include_values` và ý nghĩa/giới hạn của score.
- [ ] Viết filter `$eq`, `$gt`, `$in`, `$and`/`$or`; giải thích thiếu metadata và sai kiểu.
- [ ] Giải thích cosine, dot product, Euclidean và vai trò normalization.
- [ ] Phân biệt `update(values=..., set_metadata=...)` với upsert; giải thích re-embedding.
- [ ] So sánh delete theo ID/filter/`delete_all`, phạm vi namespace và quy trình an toàn.
- [ ] Nêu RU/WU, eventual consistency, chi phí và giới hạn phải kiểm tra theo version/cấu hình.
- [ ] Giải thích cách đo chất lượng retrieval và bảo vệ dữ liệu multi-tenant.
- [ ] Nhận biết Vectors API của khóa học khác Documents API được khuyến nghị cho dự án mới.

## 12. Tài liệu tham khảo chính thức

- [Fetch vectors — legacy Vectors API](https://docs.pinecone.io/guides/legacy/vectors-api/fetch-vectors)
- [Query by vector — API reference](https://docs.pinecone.io/reference/api/latest/data-plane/query)
- [Filter by metadata](https://docs.pinecone.io/guides/search/filter-by-metadata)
- [Update vectors — legacy Vectors API](https://docs.pinecone.io/guides/legacy/vectors-api/update-vectors)
- [Delete vectors — legacy Vectors API](https://docs.pinecone.io/guides/legacy/vectors-api/delete-vectors)
- [Understand Pinecone cost](https://docs.pinecone.io/guides/cost/understand-cost)
- [Check data freshness](https://docs.pinecone.io/guides/data/check-data-freshness)
- [Documents API](https://docs.pinecone.io/guides/get-started/documents-api)
