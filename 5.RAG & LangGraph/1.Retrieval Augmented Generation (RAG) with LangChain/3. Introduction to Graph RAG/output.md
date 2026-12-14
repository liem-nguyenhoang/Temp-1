# Introduction to Graph RAG — Tài liệu ôn phỏng vấn AI Engineer

## 1. Phạm vi và cách sử dụng

Tài liệu tổng hợp toàn bộ bốn bài trong thư mục: **From vectors to graphs**, **Storing and querying documents**, **Creating the Graph RAG chain** và **Improving graph retrieval**. Bốn PDF có nội dung giống hệt nhau: một bộ slide 62 trang cho cả chương; transcript và summary được đối chiếu với slide. Phần **Mở rộng phỏng vấn** là phân tích thực tế bổ sung, không mặc định là nội dung được khóa học chứng minh.

**Thông điệp cần nhớ:** Graph RAG dùng cấu trúc đồ thị để đưa thực thể và quan hệ vào quá trình truy hồi, sau đó cung cấp bằng chứng cho LLM trả lời. Bài học minh họa một biến thể cụ thể: **text → knowledge graph trong Neo4j → LLM sinh Cypher → truy vấn graph → LLM tổng hợp câu trả lời**. Graph RAG không bắt buộc phải thay thế vector search hay luôn sử dụng text-to-Cypher.

### Tóm tắt 60 giây

1. Vector RAG mạnh về tìm ngữ nghĩa nhưng quan hệ liên thực thể, multi-hop và tổng hợp trên toàn tập dữ liệu có thể khó khôi phục từ vài chunk độc lập.
2. Knowledge graph biểu diễn thực thể bằng **node**, quan hệ có kiểu và hướng bằng **edge**; node/edge có thể có properties. Neo4j lưu và truy vấn property graph bằng Cypher.
3. Với dữ liệu phi cấu trúc, chia tài liệu thành chunk, dùng `LLMGraphTransformer` trích xuất node/relationship, rồi ghi graph document vào Neo4j.
4. `include_source=True` liên kết source document với entity qua `MENTIONS`; `baseEntityLabel=True` gắn thêm `__Entity__` nhằm hỗ trợ indexing/import. Liên kết mention **không tự chứng minh một source ủng hộ một relationship cụ thể**.
5. Ở query time, `GraphCypherQAChain` nhận câu hỏi và schema, sinh Cypher, truy vấn Neo4j, rồi tổng hợp kết quả thành câu trả lời.
6. Giảm lỗi bằng schema phù hợp, few-shot, kiểm tra hướng quan hệ, đánh giá theo bộ câu hỏi thực tế; bảo vệ database bằng **read-only và least privilege**, không tin Cypher do LLM sinh.
7. Graph không tự giải quyết hallucination, entity resolution, dữ liệu thiếu hoặc quyền truy cập; cần đối chiếu nguồn, đánh giá end-to-end và tính chi phí xây dựng/bảo trì.

---

## 2. Vì sao cần Graph RAG?

### 2.1. Vector RAG truyền thống

```text
Indexing: tài liệu → chunk → embedding → vector store
Query:    câu hỏi → embedding → similarity search → top-k chunk → LLM → trả lời
```

Embedding ánh xạ văn bản sang vector; similarity search chọn các chunk gần câu hỏi trong không gian vector. Cách này phù hợp với tra cứu ngữ nghĩa, FAQ và bằng chứng nằm gọn trong một hoặc vài đoạn.

**Giới hạn cần hiểu đúng:**

- **Quan hệ và multi-hop:** vector có thể mã hóa một phần thông tin quan hệ, nhưng similarity search không bảo đảm khôi phục đúng các cạnh, hướng, ràng buộc hoặc chuỗi quan hệ trải rộng qua nhiều chunk.
- **Tổng hợp toàn cục:** top-k chunk có thể bỏ sót dữ liệu khi cần đếm, xếp hạng hoặc trả lời về toàn bộ corpus. Đây là vấn đề về coverage và cách truy hồi, không phải embedding hoàn toàn không thể biểu diễn chủ đề.
- **Dữ liệu có cấu trúc và hỗn hợp:** có thể chuyển chúng thành văn bản và embedding, nhưng dễ mất ý nghĩa schema, kiểu dữ liệu hoặc join chính xác. Không phải vector store không hỗ trợ dữ liệu có metadata.
- **Quy mô và hiệu năng:** chi phí tìm kiếm phụ thuộc kích thước, index ANN, cấu hình, phần cứng và yêu cầu recall. Graph traversal cũng có thể rất tốn kém; không thể kết luận graph luôn nhanh hơn vector.
- **Nguồn và giải thích:** một chunk có thể được trích dẫn, nhưng chỉ similarity score không mô tả rõ đường đi hoặc mối quan hệ được suy luận.

### 2.2. Khi graph hữu ích

Graph phù hợp khi câu hỏi phụ thuộc thực thể, quan hệ và điều kiện rõ ràng:

- “Tổ chức nào phát triển model X?” — một quan hệ.
- “Những model nào do tổ chức mà Alice làm việc cùng phát triển?” — multi-hop.
- “Model nào dùng kiến trúc A và được công bố sau năm Y?” — traversal kết hợp filter.
- “Có bao nhiêu model theo từng tổ chức?” — aggregation trên graph đủ dữ liệu.

Graph hữu ích nếu schema và dữ liệu có thể hỗ trợ truy vấn. Câu hỏi ngữ nghĩa mở, thông tin nằm trong văn bản dài hoặc quan hệ chưa trích xuất có thể phù hợp hơn với vector search. **Hybrid retrieval** kết hợp vector/keyword và graph thường đáng cân nhắc.

| Tiêu chí | Vector RAG | Graph RAG trong bài |
|---|---|---|
| Đơn vị truy hồi | Chunk gần câu hỏi về ngữ nghĩa | Node, relationship, path hoặc kết quả Cypher |
| Cơ chế query | Embedding + similarity search | LLM sinh Cypher theo schema, database thực thi |
| Thế mạnh | Tìm đoạn liên quan, cách diễn đạt đa dạng | Quan hệ tường minh, traversal, filter và aggregation |
| Điểm yếu | Quan hệ xuyên chunk, top-k coverage | Extraction/entity resolution, Cypher lỗi, graph thiếu dữ liệu |
| Chi phí bổ sung | Embedding, vector index, cập nhật chunk | Extraction, schema, graph storage, kiểm chứng và bảo trì |
| Bằng chứng | Chunk và metadata | Node/edge/path; cần gắn nguồn để kiểm chứng |

---

## 3. Nền tảng graph và Neo4j

### 3.1. Các khái niệm

- **Node/entity:** đối tượng, chẳng hạn `Model`, `Organization`, `Person`, `Document`.
- **Label/type:** phân loại node, ví dụ `:Model`; một node có thể có nhiều label.
- **Property:** cặp key–value, ví dụ `id`, `name`, `source`, `published_year`.
- **Relationship/edge:** liên kết có kiểu và hướng, ví dụ `(:Model)-[:DEVELOPED_BY]->(:Organization)`. Relationship cũng có thể có properties.
- **Path:** chuỗi node và relationship; hướng có ý nghĩa khi truy vấn.
- **Schema:** các label, relationship type, hướng và property mà ứng dụng dự kiến sử dụng. Schema thực tế phụ thuộc graph và cơ chế introspection; không nên coi schema tự sinh là ontology hoàn chỉnh hay bảo đảm mọi bản ghi có mọi property.
- **Knowledge graph:** graph dùng để biểu diễn tri thức về các thực thể và mối quan hệ; chất lượng phụ thuộc vào nguồn, extraction và cách quản trị.

```text
(:Document {source: "..."})-[:MENTIONS]->(:Model {id: "Gpt-4"})
(:Model {id: "Gpt-4"})-[:DEVELOPED_BY]->(:Organization {id: "Openai"})
```

`MENTIONS` cho biết document đề cập entity; bản thân nó không bảo đảm document có khẳng định cạnh `DEVELOPED_BY`. Hai chiều `A → B` và `B → A` không tương đương; quan hệ có thể là đối xứng trong domain nhưng graph vẫn cần biểu diễn và query có chủ đích.

### 3.2. Neo4j và Cypher

Neo4j là graph database; Cypher là ngôn ngữ khai báo dùng mô hình pattern để truy vấn. Ví dụ khóa học:

```cypher
MATCH (person:Person {name: "James"})-[:FRIEND]->(friend)
RETURN friend
```

- `MATCH` tìm pattern.
- `(person:Person {name: "James"})` là node có label và property.
- `[:FRIEND]` là relationship type; mũi tên chỉ chiều.
- `(friend)` là biến node đích; `RETURN` trả về kết quả.

Ví dụ trong slide với graph được tạo từ Wikipedia:

```cypher
MATCH (gpt4:Model {id: "Gpt-4"})-[:DEVELOPED_BY]->(org:Organization)
RETURN org
```

Slide cho kết quả `Openai`; label, `id` và cạnh phụ thuộc graph được trích xuất, không phải bảo đảm cho mọi lần chạy. Trong ứng dụng nên tham số hóa giá trị thay vì nối chuỗi:

```cypher
MATCH (m:Model {id: $model_id})-[:DEVELOPED_BY]->(org:Organization)
RETURN DISTINCT org.id AS organization
LIMIT 20
```

Tham số hóa bảo vệ **giá trị** khi ứng dụng tạo query; nó không tự làm an toàn một câu Cypher tùy ý do LLM sinh.

---

## 4. Xây dựng graph từ tài liệu

### 4.1. Luồng indexing

```text
Nguồn → loader → Document(page_content, metadata)
      → chunk → LLMGraphTransformer → GraphDocument
      → kiểm tra/chuẩn hóa → Neo4j → refresh schema
```

1. **Load:** slide dùng `WikipediaLoader(query="large language model")`; document có nội dung và metadata như title/source.
2. **Chunk:** slide minh họa `TokenTextSplitter(chunk_size=100, chunk_overlap=20)` và ba tài liệu đầu. Đây là cấu hình ví dụ, không phải giá trị tối ưu chung. Chunk quá nhỏ có thể làm mất ngữ cảnh; quá lớn tăng chi phí và khó trích xuất nhất quán. Overlap giúp giữ ngữ cảnh qua ranh giới nhưng có thể tạo fact trùng.
3. **Extract:** khởi tạo LLM, đưa vào `LLMGraphTransformer`, gọi `convert_to_graph_documents(documents)`. LLM suy ra thực thể, loại node và relationship source → target; đầu ra là `GraphDocument` chứa nodes, relationships và source.
4. **Inspect/normalize:** kiểm tra node ID, label, quan hệ, hướng, property và khả năng đối chiếu nguồn trước khi ingest. Cùng entity có thể mang nhiều tên; các entity khác nhau cũng có thể trùng tên.
5. **Persist:** kết nối Neo4j, gọi `add_graph_documents(...)`; refresh schema nếu graph thay đổi.

Ví dụ extraction theo API trong slide, mang tính minh họa và phụ thuộc phiên bản:

```python
from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

raw_documents = WikipediaLoader(query="large language model").load()
splitter = TokenTextSplitter(chunk_size=100, chunk_overlap=20)
documents = splitter.split_documents(raw_documents[:3])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
transformer = LLMGraphTransformer(llm=llm)
graph_documents = transformer.convert_to_graph_documents(documents)
```

Cần Neo4j, credentials, quyền truy cập model, network và các package phù hợp. Cấu hình API key qua environment/secret manager, không hard-code. `temperature=0` giảm tính ngẫu nhiên nhưng **không bảo đảm deterministic, đúng sự thật hoặc đầu ra giống nhau giữa các phiên bản/model**. Không nên dùng ví dụ import ngắn trong summary như `from langchain import WikipediaLoader, LLMGraphTransformer`: package/API có thể không cung cấp các symbol đó.

### 4.2. Lưu graph và xem schema

```python
import os
from langchain_community.graphs import Neo4jGraph

graph = Neo4jGraph(
    url=os.environ["NEO4J_URI"],
    username=os.environ["NEO4J_USERNAME"],
    password=os.environ["NEO4J_PASSWORD"],
)

graph.add_graph_documents(
    graph_documents,
    include_source=True,
    baseEntityLabel=True,
)
graph.refresh_schema()
print(graph.get_schema)
```

- `include_source=True`: lưu/link source document, thường qua `(:Document)-[:MENTIONS]->(:Entity)`. Metadata nguồn hỗ trợ truy vết, nhưng cần thiết kế provenance ở mức claim/relationship nếu muốn biết chính xác tài liệu nào chứng minh một cạnh.
- `baseEntityLabel=True`: thêm label `__Entity__` chung; trong implementation tương ứng có thể hỗ trợ constraint/index để tăng hiệu quả ghi hoặc tìm entity. Hiệu năng thực tế phụ thuộc phiên bản, schema và workload; không mặc định mọi query nhanh hơn.
- `graph.get_schema` là attribute/property theo API trong bài; `graph.refresh_schema()` cập nhật thông tin schema mà wrapper sử dụng. Nếu graph thay đổi, refresh trước khi xây lại chain để chain nhận schema mới; refresh graph sau khi chain đã được tạo không nhất thiết cập nhật schema đã chụp trong chain.
- Với production, dùng account ingestion được cấp đúng quyền riêng; account phục vụ query phải tách biệt và chỉ đọc.

### 4.3. Chất lượng graph — mở rộng phỏng vấn

- **Entity resolution:** canonical ID, alias, loại thực thể, ngữ cảnh; phân biệt “Apple” công ty với trái cây. Không gộp chỉ vì trùng chuỗi.
- **Ontology/schema:** giới hạn label/relationship hợp lệ khi phù hợp, thống nhất chiều và ý nghĩa của cạnh, kiểu property, đơn vị, thời gian và điều kiện uniqueness.
- **Provenance:** lưu document ID, chunk ID, span hoặc trích đoạn, thời điểm và phiên bản extraction cho từng claim. Chỉ giữ URL của entity là chưa đủ để kiểm chứng quan hệ.
- **Chất lượng extraction:** phát hiện entity/relationship thiếu hoặc bịa; dùng validation, audit mẫu có nhãn và human review cho dữ liệu quan trọng.
- **Update/delete:** xác định nguồn là system of record, quy tắc merge/idempotency, thay thế claim khi tài liệu cập nhật, xóa hoặc hết hiệu lực. Tránh xóa entity dùng chung khi chỉ một nguồn bị xóa.
- **Mâu thuẫn và thời gian:** giữ các claim có nguồn/thời gian khác nhau thay vì tùy ý ghi đè; thể hiện valid time hoặc version khi nghiệp vụ cần.

---

## 5. Graph RAG chain

### 5.1. Hai bước xử lý chính

```text
                         ┌─ graph schema ─┐
User question ──────────►│ LLM 1: Cypher  │
                         └───────┬────────┘
                                 ▼
                       kiểm tra / policy
                                 ▼
                         Neo4j thực thi
                                 ▼
                      kết quả graph / evidence
                                 ▼
                   LLM 2: tổng hợp có căn cứ
                                 ▼
                         câu trả lời
```

`GraphCypherQAChain` đóng gói hai logical chain: **generate Cypher** và **QA/summarize results**. Cùng một model có thể làm cả hai; các tham số `cypher_llm`, `qa_llm`, `cypher_prompt`, `qa_prompt` cho phép tùy biến theo API tương ứng. Sinh Cypher dựa trên schema, không dựa vào khả năng LLM “biết sẵn” dữ liệu trong graph.

```python
from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain

chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True,
)
result = chain.invoke({"query": "Tổ chức nào phát triển model Gpt-4?"})
print(result["result"])
```

**Cảnh báo:** một số phiên bản yêu cầu `allow_dangerous_requests=True`; tham số này chỉ xác nhận chấp nhận rủi ro, **không** lọc query nguy hiểm hay biến database thành read-only. Ví dụ chỉ nên chạy trong môi trường được cô lập, với Neo4j credential read-only và quyền tối thiểu. Dùng `verbose=True` khi debug có kiểm soát; log có thể chứa câu hỏi, Cypher và dữ liệu nhạy cảm. Package, đường dẫn import và tham số thay đổi theo phiên bản LangChain; pin các phiên bản tương thích và kiểm tra tài liệu API của phiên bản đang dùng.

### 5.2. Đọc output và giới hạn

Slide dùng câu hỏi “What is the most accurate model?” và minh họa:

```cypher
MATCH (m:Model)
RETURN m
ORDER BY m.accuracy DESC
LIMIT 1
```

Slide trả về `Artificial Neural Networks`, nhưng đó **không phải bằng chứng đáng tin để khẳng định model này chính xác nhất**: chưa xác lập metric, benchmark, đơn vị, điều kiện so sánh, dữ liệu đầy đủ hay property `accuracy` tồn tại/đáng tin. Nếu giá trị thiếu hoặc không so sánh được, phải báo thiếu bằng chứng hoặc làm rõ câu hỏi, thay vì suy diễn từ output.

Lỗi có thể đến từ từng tầng: extraction sai → schema thiếu → Cypher sai hướng/điều kiện → graph result thiếu → LLM diễn giải sai. Cần quan sát query và evidence, không chỉ xem câu trả lời cuối.

---

## 6. Cải thiện graph retrieval

### 6.1. Lọc schema

```python
chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    exclude_types=["Concept"],
    validate_cypher=True,
    allow_dangerous_requests=True,
)
```

`exclude_types` giúp rút gọn các **type** được đưa vào schema dùng để sinh query; một số API còn hỗ trợ `include_types`. Mục tiêu là giảm nhiễu và tập lựa chọn, nhưng lọc quá mạnh sẽ làm mất đường đi hoặc property cần thiết. Đây không phải xóa node khỏi Neo4j, không phải cơ chế bảo mật, và không nên hiểu `Concept` là một property. Kiểm tra schema mà chain thực sự nhận; `graph.get_schema` không nhất thiết thay đổi khi chain lọc schema.

### 6.2. Kiểm tra hướng Cypher

`validate_cypher=True` trong chain của bài chủ yếu hỗ trợ đối chiếu/correct **hướng relationship** theo schema. Hành vi chính xác phụ thuộc implementation/phiên bản. Nó không bảo đảm toàn bộ cú pháp, tính đúng đắn ngữ nghĩa, property, quyền truy cập, chi phí query, hoặc sự an toàn. Cần bổ sung chính sách read-only, kiểm tra query, timeout và giới hạn kết quả.

### 6.3. Few-shot text-to-Cypher

Cung cấp các cặp câu hỏi–query đúng với schema thực tế; ví dụ phải bao phủ hướng quan hệ, filter, aggregation, ngôn ngữ và lỗi thường gặp. Không sao chép mù quáng ví dụ trong slide: một ví dụ đếm node `Concept` có ID cố định nhưng lại diễn giải là đếm các model, và các ví dụ khác giả định property/quan hệ chưa chắc tồn tại.

Ví dụ dưới đây **giả định** graph có schema `(:Model {id})-[:DEVELOPED_BY]->(:Organization {id})`; không chạy được đúng nếu schema khác:

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {
        "question": "Tổ chức nào phát triển model Gpt-4?",
        "query": (
            "MATCH (m:Model {id: 'Gpt-4'})-[:DEVELOPED_BY]->(o:Organization) "
            "RETURN DISTINCT o.id AS organization LIMIT 20"
        ),
    },
    {
        "question": "Có bao nhiêu model trong graph?",
        "query": "MATCH (m:Model) RETURN count(DISTINCT m) AS model_count",
    },
]

example_prompt = PromptTemplate.from_template(
    "Câu hỏi: {question}\nCypher: {query}"
)
cypher_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix=(
        "Tạo một Cypher chỉ đọc theo schema sau; chỉ trả về Cypher.\n"
        "Schema:\n{schema}\n\nVí dụ:"
    ),
    suffix="Câu hỏi: {question}\nCypher:",
    input_variables=["schema", "question"],
)
```

Truyền `cypher_prompt=cypher_prompt` vào `GraphCypherQAChain.from_llm(...)` cùng graph, LLM và các tùy chọn ở trên. Cả `{schema}` và `{question}` cần được cung cấp theo contract của chain/version; chỉ liệt kê `question` trong `input_variables` trong khi prompt còn `{schema}` là dễ gây lỗi hoặc phụ thuộc cách template suy luận biến. Một prompt yêu cầu “chỉ đọc” là hướng dẫn, **không phải security boundary**.

### 6.4. Các kỹ thuật bổ sung

- Chọn ví dụ few-shot theo độ tương đồng và schema, kiểm tra trên tập held-out để tránh overfit.
- Entity linking từ câu hỏi tới canonical ID; xử lý alias, mơ hồ và entity không tồn tại.
- Tách query generation khỏi execution; kiểm tra cú pháp/policy, giới hạn loại thao tác và cấu trúc trước khi thực thi.
- Khi cần đưa text gốc vào câu trả lời, truy hồi source chunks theo provenance, không chỉ đưa ID node.
- Với câu hỏi ngữ nghĩa mở, kết hợp keyword/vector để chọn seed entities/chunks, rồi mở rộng graph có giới hạn hop; rerank và loại trùng bằng chứng.
- Với câu hỏi tổng quan toàn corpus, có thể cân nhắc community detection và community summaries; đây là một biến thể GraphRAG khác, không phải tính năng tự động của `GraphCypherQAChain` trong bài.

---

## 7. Thiết kế production và đánh giá — mở rộng phỏng vấn

### 7.1. An toàn và vận hành

1. **Database:** tài khoản query read-only, least privilege và tách khỏi tài khoản ingest; không cho phép quyền ghi/schema/admin hoặc procedure không cần thiết. Áp dụng tenant/document-level access control theo quyền thực của người dùng.
2. **Query:** không tin Cypher do LLM sinh. Kiểm tra bằng parser/allowlist phù hợp và enforcement tại database; đặt timeout, giới hạn hop/kết quả, kiểm soát tài nguyên. `LIMIT` đơn thuần không bảo đảm query rẻ hoặc an toàn.
3. **Prompt injection:** câu hỏi và tài liệu truy hồi đều là dữ liệu không đáng tin; không để chúng ghi đè instruction hoặc quyền. Read-only không ngăn rò rỉ dữ liệu mà tài khoản vẫn được phép đọc.
4. **Bằng chứng:** đưa citations/đường dẫn tới chunk hoặc claim, kiểm tra answer có được chứng minh bởi kết quả; từ chối hoặc nêu thiếu dữ liệu khi không đủ căn cứ.
5. **Observability:** ghi schema version, model/prompt version, query, latency, số kết quả, lỗi và trace; redact dữ liệu nhạy cảm, kiểm soát quyền xem log.
6. **Freshness:** thiết kế incremental ingestion, đồng bộ xóa/cập nhật, kiểm tra drift và khả năng khôi phục; refresh schema và rebuild chain khi cần.
7. **Resilience:** xử lý lỗi kết nối, Cypher sai, timeout và kết quả rỗng rõ ràng; retry có giới hạn khi phù hợp, không biến lỗi thành câu trả lời có vẻ thành công.

### 7.2. Đánh giá theo từng tầng

Xây tập câu hỏi kèm đáp án, bằng chứng nguồn và, khi có thể, Cypher tham chiếu; tách train/dev/test theo entity, tài liệu hoặc thời gian để hạn chế leakage.

| Tầng | Đánh giá gợi ý | Ví dụ lỗi |
|---|---|---|
| Extraction/graph | Entity & relation precision/recall/F1 trên tập gán nhãn; correctness của ID, hướng, provenance | Bịa cạnh, gộp nhầm entity |
| Text-to-Cypher | Syntax/execution success; **execution accuracy** so với kết quả chuẩn; kiểm tra hướng và điều kiện | Query chạy được nhưng sai filter |
| Retrieval | Evidence recall@k/precision@k khi có ground truth; path/source coverage | Thiếu chunk chứng minh claim |
| Answer | Correctness, faithfulness/groundedness, citation correctness, khả năng từ chối | Trả lời trôi chảy nhưng không có bằng chứng |
| Hệ thống | p50/p95 latency, chi phí ingest/query, timeout/error rate, freshness, vi phạm ACL | Đúng nhưng quá chậm hoặc lộ dữ liệu |

`precision = TP / (TP + FP)`, `recall = TP / (TP + FN)`, `F1 = 2PR / (P + R)` khi mẫu số xác định; quy định rõ đơn vị đánh giá entity/cạnh và cách match. Execution success chỉ cho biết query chạy được, **không** chứng minh câu trả lời đúng. Exact-match Cypher có thể chấm sai query tương đương; execution accuracy cũng cần database fixture đủ phân biệt các query sai.

So sánh ít nhất **vector RAG**, **graph-only** và **hybrid** trên cùng dataset, phân nhóm single-hop/multi-hop/aggregation/câu hỏi không có đáp án; so sánh chất lượng cùng latency, chi phí và bảo trì. Không giả định graph thắng mọi workload.

---

## 8. Câu hỏi phỏng vấn và trả lời ngắn

1. **Graph RAG khác vector RAG thế nào?** Vector RAG thường truy hồi chunk theo độ gần ngữ nghĩa; Graph RAG khai thác node, cạnh và path để truy hồi hoặc tổ chức bằng chứng. Hai cách có thể kết hợp.
2. **Khi nào không nên dùng graph-only?** Khi chủ yếu cần semantic search trên tài liệu mới, quan hệ ít giá trị, graph thiếu coverage hoặc chi phí extraction/vận hành vượt lợi ích. Chọn theo benchmark thực tế.
3. **Vì sao cần schema cho text-to-Cypher?** Để model biết label, property, relationship type và hướng có thể sử dụng. Schema đúng vẫn không bảo đảm query đúng.
4. **`GraphCypherQAChain` làm gì?** Sinh Cypher từ câu hỏi + schema, thực thi trên graph, rồi tổng hợp kết quả. Đây là một implementation cụ thể, không đại diện mọi hệ Graph RAG.
5. **`include_source=True` giải quyết provenance chưa?** Nó liên kết document–entity qua `MENTIONS`; chưa chứng minh document hỗ trợ cạnh hay câu trả lời. Cần provenance ở mức claim/relationship và chunk.
6. **`baseEntityLabel=True` dùng để làm gì?** Gắn label chung `__Entity__`, có thể hỗ trợ indexing/merge trong implementation; không phải bảo đảm tăng tốc mọi truy vấn.
7. **`validate_cypher=True` có ngăn query phá dữ liệu?** Không. Nó chủ yếu xử lý hướng quan hệ theo schema trong implementation của bài; phải dùng credential read-only, policy và giới hạn tài nguyên.
8. **Tại sao `temperature=0` chưa đủ?** Giảm ngẫu nhiên chứ không loại bỏ hallucination, extraction sai, thay đổi model/backend hay mơ hồ.
9. **Xử lý hai entity cùng tên?** Dựa vào type, canonical ID, alias, ngữ cảnh và nguồn; không merge chỉ dựa vào tên.
10. **Nếu câu trả lời sai dù Cypher chạy thành công?** Kiểm tra lần lượt ground truth → dữ liệu graph → schema → query/parameters → kết quả thực thi → ngữ cảnh/citations → bước tổng hợp.
11. **Tại sao `exclude_types` không bảo mật?** Nó giới hạn schema được cung cấp cho model, không xóa dữ liệu và không thay thế quyền thực thi tại database.
12. **Làm sao đo graph có tốt hơn vector?** Dùng cùng tập test và ground truth, so sánh retrieval/evidence, correctness, faithfulness, latency và chi phí; phân tích theo loại câu hỏi.
13. **Graph RAG có luôn cần LLM sinh Cypher?** Không; có thể dùng truy vấn mẫu, entity linking + traversal, hybrid retrieval hoặc các phương pháp graph khác.
14. **Nếu câu hỏi yêu cầu “model chính xác nhất”?** Làm rõ benchmark, metric, thời gian và tập model; chỉ xếp hạng khi graph có dữ liệu so sánh hợp lệ, nếu không nêu thiếu bằng chứng.
15. **Cập nhật/xóa tài liệu ảnh hưởng graph ra sao?** Cần provenance và pipeline đồng bộ để cập nhật hoặc thu hồi claim của nguồn, giữ entity/cạnh vẫn được các nguồn khác hỗ trợ.
16. **Graph RAG và LangGraph có giống nhau?** Không. Graph RAG nói về cách biểu diễn/truy hồi tri thức; LangGraph là framework điều phối workflow/state của ứng dụng. Có thể dùng cùng nhau nhưng không phụ thuộc nhau; chương này tập trung Graph RAG.

---

## 9. Checklist trước phỏng vấn

- [ ] Vẽ được hai pipeline indexing/query và phân biệt vector, graph-only, hybrid.
- [ ] Giải thích node, label, property, directed edge, path, schema và một câu `MATCH ... RETURN`.
- [ ] Nêu được `WikipediaLoader` → splitter → `LLMGraphTransformer` → `GraphDocument` → `Neo4jGraph`.
- [ ] Giải thích `MENTIONS`, giới hạn provenance, `__Entity__`, `refresh_schema`.
- [ ] Mô tả hai bước của `GraphCypherQAChain`, schema trong prompt và rủi ro text-to-Cypher.
- [ ] So sánh `exclude_types`, `validate_cypher`, few-shot; biết chúng **không** thay thế phân quyền.
- [ ] Thiết kế đánh giá extraction, query, retrieval, answer và vận hành; chuẩn bị ví dụ multi-hop và empty result.
- [ ] Nêu trade-off về entity resolution, freshness, security, latency và chi phí.

## 10. Nguồn trong thư mục

- [Bài 1: Summary](1.From%20vectors%20to%20graphs/Summary.txt) · [Transcript](1.From%20vectors%20to%20graphs/Transcript.txt)
- [Bài 2: Summary](2.Storing%20and%20querying%20documents/Summary.txt) · [Transcript](2.Storing%20and%20querying%20documents/Transcript.txt)
- [Bài 3: Summary](3.Creating%20the%20Graph%20RAG%20chain/Summary.txt) · [Transcript](3.Creating%20the%20Graph%20RAG%20chain/Transcript.txt)
- [Bài 4: Summary](4.Improving%20graph%20retrieval/Summary.txt) · [Transcript](4.Improving%20graph%20retrieval/Transcript.txt)
- [Bộ slide chung 62 trang](1.From%20vectors%20to%20graphs/chapter3.pdf): bài 1 trang 1–15; bài 2 trang 16–29; bài 3 trang 30–44; bài 4 trang 45–53; các trang sau tổng kết khóa học. Bốn bản PDF trong thư mục có cùng nội dung.
