# Improving the RAG Architecture với LangChain — Ôn phỏng vấn AI Engineer

## 1. Phạm vi và bản đồ kiến thức

Tài liệu tổng hợp toàn bộ bốn bài trong thư mục: **load và chia code**, **advanced splitting**, **tối ưu retrieval**, và **đánh giá RAG**. Nội dung triển khai, ví dụ minh họa, công thức mở rộng và câu hỏi phỏng vấn được bổ sung để hỗ trợ thực hành; chúng không nhất thiết xuất hiện nguyên văn trong khóa học.

| Bài | Nguồn trong thư mục | Trọng tâm |
|---|---|---|
| 1 | [Summary](<1.Loading and splitting code files/Summary.txt>), [Transcript](<1.Loading and splitting code files/Transcript.txt>), [slide](<1.Loading and splitting code files/chapter2.pdf>) | Markdown/Python loader, chia code theo ngôn ngữ |
| 2 | [Summary](<2.Advanced splitting methods/Summary.txt>), [Transcript](<2.Advanced splitting methods/Transcript.txt>), [slide](<2.Advanced splitting methods/chapter2 (1).pdf>) | Token splitting và semantic splitting |
| 3 | [Summary](<3.Optimizing document retrieval/Summary.txt>), [Transcript](<3.Optimizing document retrieval/Transcript.txt>), [slide](<3.Optimizing document retrieval/chapter2.pdf>) | Dense vs sparse retrieval, TF-IDF, BM25 |
| 4 | [Summary](<4.Introduction to RAG evaluation/Summary.txt>), [Transcript](<4.Introduction to RAG evaluation/Transcript.txt>), [slide](<4.Introduction to RAG evaluation/chapter2 (1).pdf>) | Đánh giá correctness, faithfulness, context precision |

Bốn PDF có cùng SHA-256 và đều là bản slide 49 trang của cả chương. Một số trang chỉ chứa hình nên được đối chiếu thêm với transcript. Các thư mục khác không thuộc phạm vi tổng hợp.

### Câu trả lời 30 giây

> Để cải thiện RAG, tôi kiểm tra dữ liệu đầu vào và chia tài liệu phù hợp với cấu trúc nội dung; với code có thể dùng language-aware splitting, với giới hạn context cần tính token, còn semantic splitting hữu ích khi chủ đề thay đổi. Ở retrieval, dense mạnh về ngữ nghĩa, BM25 mạnh với từ khóa và mã lỗi; có thể kết hợp hai nhánh khi đánh giá cho thấy có lợi. Cuối cùng, tôi đánh giá retrieval, độ bám context và độ đúng đầu ra riêng biệt trên tập dữ liệu đại diện, rồi tối ưu theo chất lượng, độ trễ và chi phí.

```text
INDEXING
Markdown / Python / tài liệu
  -> loader -> Document(text, metadata) -> chunking
  -> [dense embedding -> vector index] và/hoặc [token hóa -> BM25 index]

QUERY
câu hỏi -> [dense search] và/hoặc [BM25 search]
        -> (tùy chọn: fusion, rerank, lọc) -> context + câu hỏi -> LLM -> câu trả lời
                         |                                |
                  đánh giá retrieval             faithfulness / correctness
```

Ba bài toán phải tách biệt: **có tìm được bằng chứng không**, **câu trả lời có dựa trên bằng chứng không**, và **câu trả lời có đúng với thực tế/yêu cầu không**. Tối ưu một khâu không tự động sửa được lỗi của khâu khác.

## 2. Loading Markdown và Python

### 2.1. LangChain `Document`

Loader chuyển nguồn dữ liệu thành danh sách `Document`. Hai thuộc tính cần nhớ:

- `page_content`: văn bản được chia, đánh chỉ mục hoặc đưa vào prompt.
- `metadata`: thông tin phụ như `source`, tùy loader/phiên bản; hữu ích để lọc, trích dẫn và truy vết.

Ví dụ trong slide: `UnstructuredMarkdownLoader` cho Markdown và `PythonLoader` cho Python. Các loader này xử lý **nội dung file**; không mặc định hiểu đầy đủ quan hệ giữa các module, dependency hoặc ý nghĩa chương trình.

```python
from langchain_community.document_loaders import (
    PythonLoader,
    UnstructuredMarkdownLoader,
)

markdown_docs = UnstructuredMarkdownLoader("README.md").load()
python_docs = PythonLoader("chatbot.py").load()

for document in (markdown_docs[0], python_docs[0]):
    print(document.page_content[:200])
    print(document.metadata)
```

`.load()` đưa kết quả vào bộ nhớ; với repository lớn cần cân nhắc nạp theo lô/lazy loading nếu loader hỗ trợ. Việc đọc file không có nghĩa là code được thực thi. Có thể cần dependency tùy chọn như `unstructured` để dùng Markdown loader; cài theo hướng dẫn của phiên bản package đang dùng.

**Kiểm tra trước khi index:** encoding; file rỗng/sinh tự động/trùng lặp; binary và file quá lớn; nội dung, ngôn ngữ, version và quyền truy cập; metadata nguồn. Không index secret hoặc gửi code nội bộ tới dịch vụ bên ngoài khi chưa được phép. Nếu cần trả lời theo dòng/symbol/version, thiết kế và lưu metadata đó từ pipeline ingestion; đừng giả định loader tự cung cấp.

### 2.2. Vì sao chia code khó?

Code có cấu trúc: import, decorator, class, function, method và quan hệ gọi. Nếu tách `class Anthropic:` ở cuối chunk trước, còn method nằm ở chunk sau, chunk sau mất thông tin class sở hữu method. Slide minh họa đúng lỗi này với splitter ký tự thông thường.

Ngoài biên class/function, hệ thống hỏi đáp code có thể cần thông tin định nghĩa ở file khác, import và call graph; chỉ tăng overlap không giải quyết đầy đủ quan hệ liên file.

## 3. Chia code theo ngôn ngữ

### 3.1. `RecursiveCharacterTextSplitter.from_language`

Splitter đệ quy thử các separator theo thứ tự ưu tiên rồi dùng separator mịn hơn khi đoạn vẫn quá dài. `from_language(language=Language.PYTHON, ...)` thiết lập separator phù hợp code Python, ưu tiên các mẫu gần định nghĩa class/function thay vì chỉ dựa vào đoạn, dòng và từ.

```python
from langchain_community.document_loaders import PythonLoader
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

documents = PythonLoader("chatbot.py").load()
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=150,
    chunk_overlap=10,
)
chunks = splitter.split_documents(documents)

for chunk in chunks:
    print(chunk.metadata)
    print(chunk.page_content)
```

Với cấu hình trên, `chunk_size` và `chunk_overlap` được đo theo ký tự theo hàm đo mặc định; `150` và `10` chỉ để minh họa như slide, không phải giá trị tối ưu. `split_documents` nhận và trả về các `Document`; `split_text` nhận string và trả về các string.

**Giới hạn quan trọng:**

1. Đây là heuristic dựa trên separator, **không phải parser AST** và không bảo đảm chunk là code hợp lệ/chạy được.
2. Class/function dài hơn `chunk_size` vẫn có thể bị tách; một chunk cũng có thể chứa nhiều symbol. Decorator, import hoặc class cha có thể ở chunk khác.
3. Separator cụ thể và hành vi có thể khác theo phiên bản. Cần xem chunk thực tế và đánh giá query, không chỉ xem cấu hình.
4. Overlap là mục tiêu theo cách splitter gộp đoạn; không nên giả định mọi cặp chunk đều lặp chính xác số ký tự được cấu hình.

**Bổ sung thực tế:** với codebase phức tạp, cân nhắc parser AST/tree-sitter để lấy ranh giới symbol và metadata như đường dẫn, signature, tên class/function, số dòng, commit/version. Vẫn cần chiến lược xử lý symbol dài, module context và quan hệ liên file; AST không tự giải quyết toàn bộ retrieval.

## 4. Advanced splitting

### 4.1. Character vs token

LLM xử lý token, không xử lý “một ký tự = một token”. Tỉ lệ token/ký tự thay đổi theo tokenizer, ngôn ngữ, code và nội dung. Ví dụ tiếng Việt hoặc chuỗi ký tự lạ không nhất thiết có tỉ lệ như tiếng Anh. Do đó, giới hạn theo ký tự không đảm bảo một prompt tổng sẽ nằm trong context window.

`TokenTextSplitter` trong bài chia trực tiếp theo token của encoding đã chọn:

```python
import tiktoken
from langchain_text_splitters import TokenTextSplitter

text = "Mary had a little lamb, its fleece was white as snow."
encoding = tiktoken.encoding_for_model("gpt-4o-mini")
splitter = TokenTextSplitter(
    encoding_name=encoding.name,
    chunk_size=10,
    chunk_overlap=2,
)
chunks = splitter.split_text(text)

for index, chunk in enumerate(chunks, start=1):
    print(index, len(encoding.encode(chunk)), repr(chunk))
```

`chunk_size=10` và `chunk_overlap=2` tính theo token của encoding đã chọn; slide dùng một ví dụ 10 token và overlap 2. Kiểm tra output thực tế và dùng đúng tokenizer của model. Một số model không được `tiktoken` nhận diện hoặc dùng tokenizer khác; khi đó cần tokenizer phù hợp, không âm thầm coi encoding bất kỳ là chính xác. Chia token trực tiếp cũng có thể gây vấn đề với ký tự Unicode nhiều byte; kiểm thử nội dung đa ngôn ngữ và cân nhắc splitter theo cấu trúc nhưng đo bằng tokenizer nếu cần.

**Budget cho toàn prompt** phải bao gồm tất cả thành phần, không chỉ từng chunk:

```text
token(system + instruction + question + retrieved context
      + lịch sử hội thoại + metadata/trích dẫn + format của model)
  + token dự phòng cho output <= context window của model
```

Phân biệt giới hạn input của **embedding model** khi index/query với context window của **generative model**; chúng có thể dùng tokenizer và giới hạn khác nhau. Sau retrieval, cần đo tổng prompt thực tế, cắt/lọc context có chủ đích và dành chỗ cho câu trả lời; `k × chunk_size` chỉ là ước lượng, nhất là khi chunk được đo bằng tokenizer khác.

### 4.2. Semantic splitting

Ý tưởng là tách tại điểm văn bản đổi chủ đề. Một cách thường dùng:

1. Chia nội dung ban đầu thành câu hoặc các đơn vị nhỏ.
2. Tạo embedding cho các câu hoặc nhóm câu lân cận.
3. Tính mức khác biệt giữa các embedding lân cận.
4. Xác định breakpoint theo chiến lược/ngưỡng và ghép các đơn vị thành chunk.

Ví dụ trong slide dùng `SemanticChunker` và `OpenAIEmbeddings`:

```python
import os

from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

documents = [
    Document(page_content="RAG retrieves documents. It uses them to answer questions. "
                          "Dogs are domesticated animals. They often live with people.")
]
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.environ["OPENAI_API_KEY"],
)
splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="gradient",
    breakpoint_threshold_amount=0.8,
)
chunks = splitter.split_documents(documents)
for chunk in chunks:
    print(chunk.page_content)
```

Đây là minh họa API và thông số của slide, không cam kết chia đúng giữa hai chủ đề trên mọi model/phiên bản. `langchain-experimental` là package thử nghiệm; version và hành vi có thể thay đổi. API key được lấy từ biến môi trường; ví dụ gọi embedding bên ngoài và có thể phát sinh chi phí.

**Không diễn giải `0.8` là “80% giống nhau” hay cosine similarity cố định.** Ý nghĩa phụ thuộc `breakpoint_threshold_type` và implementation; chẳng hạn trong các bản `SemanticChunker` dùng gradient percentile, amount được đưa vào percentile của gradient khoảng cách, không phải một cosine similarity. Giá trị minh họa trong slide không chứng minh là tối ưu; kiểm tra version, miền tham số, phân bố chunk và thực nghiệm trước khi chọn.

Semantic splitting có thể giữ các ý liên quan tốt hơn fixed-size splitting nhưng cần embedding khi lập chỉ mục, tăng thời gian/chi phí, nhạy với embedding model và có thể tạo chunk quá dài hoặc quá ngắn. Một phương án thực tế là semantic splitting rồi kiểm tra và chia tiếp các chunk vượt giới hạn token; đánh giá xem điều này thực sự cải thiện retrieval hay không.

### 4.3. Chọn splitter

| Phương pháp | Phù hợp | Đổi lại / rủi ro |
|---|---|---|
| Recursive theo ký tự | Baseline đơn giản, văn bản thông thường | Không đảm bảo ranh giới ngữ nghĩa hay token |
| Theo cấu trúc/ngôn ngữ | Markdown có heading, code có class/function | Heuristic có thể cắt symbol dài; cần xử lý context liên file |
| Theo token | Cần giới hạn kích thước theo tokenizer | Có thể cắt ngang ý; khác tokenizer thì số đo khác |
| Semantic | Tài liệu có chuyển chủ đề tự nhiên | Tốn embedding; kích thước biến thiên; threshold cần tuning |
| AST-aware — bổ sung | Code cần tra cứu symbol chính xác | Tăng độ phức tạp; vẫn cần chiến lược quan hệ và context |

Không có phương pháp tốt nhất cho mọi dữ liệu. So sánh bằng cùng tập câu hỏi, kiểm tra phân bố kích thước, chất lượng retrieval, độ trễ và chi phí. Chunk lớn giữ context nhưng có thể thêm nhiễu; chunk nhỏ có thể chính xác ở mức đoạn nhưng thiếu điều kiện. Overlap giúp giảm mất ngữ cảnh tại biên nhưng làm tăng trùng lặp, lưu trữ và token.

## 5. Tối ưu document retrieval

### 5.1. Dense retrieval

Dense retrieval mã hóa query và chunk thành vector thường có phần lớn phần tử khác 0, sau đó xếp hạng theo metric tương thích với model/index, ví dụ cosine similarity, dot product hoặc khoảng cách Euclidean. Dense retrieval thường tốt khi câu hỏi diễn đạt khác văn bản nhưng cùng ý nghĩa.

**Hạn chế:** có chi phí tạo embedding, lưu trữ và tìm kiếm; chất lượng phụ thuộc model và domain; có thể bỏ sót identifier, mã lỗi, phiên bản hoặc từ hiếm. Không phải mọi dense model/index có cùng chi phí hay cùng hiệu năng. Điểm similarity cũng không tự là xác suất câu trả lời đúng.

### 5.2. Sparse / lexical retrieval

Sparse retrieval truyền thống dựa vào các term trong query và document; biểu diễn tương ứng có phần lớn trọng số bằng 0. Các term quan trọng thường làm kết quả dễ giải thích hơn. Nó có thể mạnh với exact match, tên hàm, mã lỗi và thuật ngữ hiếm, nhưng dễ hụt khi query dùng từ đồng nghĩa hoặc paraphrase.

Hiệu năng lexical phụ thuộc rất nhiều vào **tokenization và normalization**: chữ hoa/thường, dấu tiếng Việt, dấu câu, `snake_case`, camelCase, đường dẫn và ký hiệu trong mã lỗi. Kiểm tra cách index và query được xử lý; exact match không tự bảo đảm nếu preprocessing đã làm mất thông tin.

### 5.3. TF-IDF và BM25

- **TF-IDF:** tăng trọng số term xuất hiện trong document và giảm trọng số term quá phổ biến trong corpus. Có nhiều biến thể chuẩn hóa/log; không có một công thức duy nhất cho mọi implementation.
- **BM25:** mô hình xếp hạng lexical dựa trên term frequency, document frequency và độ dài document. Điểm tăng theo tần suất term nhưng **bão hòa**, tránh việc lặp từ nhiều lần tăng điểm gần tuyến tính; có chuẩn hóa theo độ dài.

Một dạng BM25 thường gặp:

```text
score(D, Q) = Σ IDF(t) × [ f(t,D) × (k1 + 1) /
                  (f(t,D) + k1 × (1 - b + b × |D|/avgdl)) ]
              với mỗi term t trong Q
```

Trong đó `f(t,D)` là số lần term xuất hiện trong document; `|D|` là độ dài document; `avgdl` là độ dài trung bình; `k1` điều chỉnh độ bão hòa term frequency; `b` điều chỉnh mức chuẩn hóa theo độ dài. Công thức IDF, xử lý term trùng và preprocessing khác nhau theo thư viện. BM25 là **hàm xếp hạng lexical**, không cần mô hình embedding dense; đừng đồng nhất điểm BM25 với cosine similarity hoặc xác suất.

| Tiêu chí | Dense | BM25 / lexical |
|---|---|---|
| Tín hiệu | Vector ngữ nghĩa học được | Term match, độ hiếm, tần suất, độ dài |
| Thế mạnh | Paraphrase, liên hệ ngữ nghĩa | Identifier, keyword, từ hiếm |
| Điểm yếu | Từ hiếm/chính xác có thể bị bỏ sót | Đồng nghĩa/paraphrase, phụ thuộc tokenizer |
| Chi phí | Embedding và vector search | Index term và lexical search; chi phí tùy quy mô/hệ thống |

Đây là xu hướng, không phải bảo đảm cho mọi model hay corpus.

### 5.4. `BM25Retriever` trong LangChain

```python
from langchain_community.retrievers import BM25Retriever

texts = [
    "Python was created by Guido van Rossum and released in 1991.",
    "Python is a popular language for machine learning.",
    "PyTorch is a popular Python library for AI and machine learning.",
]
retriever = BM25Retriever.from_texts(texts, k=3)
results = retriever.invoke("When was Python created?")

for document in results:
    print(document.page_content)
```

Trong ví dụ của slide, câu có “created” và “1991” đứng đầu. `.from_texts()` nhận string; `.from_documents()` nhận `Document` và phù hợp khi cần giữ metadata. `k` là số kết quả yêu cầu, không phải ngưỡng đảm bảo các kết quả đều liên quan. Package `rank_bm25` có thể cần được cài riêng. Khác với snippet trong một file summary, ví dụ theo slide dùng import `langchain_community.retrievers` và gọi `.invoke()`; API phụ thuộc version.

### 5.5. BM25 trong LCEL RAG

Ví dụ độc lập dưới đây minh họa cách đưa kết quả BM25 vào prompt. Cần `langchain-community`, `langchain-core`, `langchain-openai`, `rank_bm25` và `OPENAI_API_KEY`; tên package/API tùy phiên bản. Đây là ví dụ học tập, không phải khẳng định đã chạy trên môi trường cụ thể.

```python
import os

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

documents = [
    Document(
        page_content="Python was created by Guido van Rossum and released in 1991.",
        metadata={"source": "python-history.txt"},
    ),
    Document(
        page_content="Python is used for machine learning and data science.",
        metadata={"source": "python-uses.txt"},
    ),
]
retriever = BM25Retriever.from_documents(documents, k=2)

def format_documents(docs: list[Document]) -> str:
    return "\n\n".join(
        f"Source: {doc.metadata['source']}\n{doc.page_content}" for doc in docs
    )

prompt = ChatPromptTemplate.from_template(
    "Answer using only the context below. If it is insufficient, say you do not know. "
    "Cite the source of each factual claim.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)
llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.environ["OPENAI_API_KEY"])
chain = (
    {
        "context": retriever | RunnableLambda(format_documents),
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)
print(chain.invoke("When was Python created?"))
```

Trong LCEL, dictionary chạy các nhánh trên cùng input: retriever trả `Document`, formatter biến chúng thành context string, `RunnablePassthrough` giữ nguyên câu hỏi; prompt kết hợp hai biến, LLM sinh câu trả lời, parser chuyển output thành string. Prompt yêu cầu trích dẫn/abstain **không bảo đảm** model luôn tuân thủ; ứng dụng thực tế cần kiểm tra trích dẫn và có cơ chế kiểm soát.

### 5.6. Hybrid retrieval và reranking — bổ sung

Kết hợp BM25 + dense để khai thác exact match lẫn semantic match:

1. Lấy candidate từ hai retriever, áp dụng cùng chính sách metadata/quyền truy cập.
2. Deduplicate bằng chunk ID ổn định; kết hợp ranking, ví dụ **Reciprocal Rank Fusion (RRF)**: `score(d) = Σ 1 / (c + rank_i(d))`, cộng trên các danh sách có chứa `d`, với `c` là hằng số làm mượt.
3. Tùy chọn rerank tập candidate bằng model đánh giá mức liên quan query–chunk.
4. Chọn context trong budget và cung cấp nguồn cho LLM.

Không cộng trực tiếp raw BM25 score và cosine score khi chưa xử lý khác biệt thang đo. Hybrid/rerank có thể cải thiện recall hoặc thứ tự nhưng tăng latency, độ phức tạp và chi phí; cần benchmark. Metadata filtering và kiểm soát quyền phải thực thi ở tầng truy xuất trước khi nội dung được gửi cho model, không chỉ yêu cầu trong prompt.

## 6. Đánh giá RAG

### 6.1. Các lớp đánh giá

| Lớp | Câu hỏi | Ví dụ chỉ số |
|---|---|---|
| Retrieval | Có tìm được bằng chứng cần thiết và xếp nó lên cao không? | Context precision, Recall@k, MRR, nDCG |
| Generation | Câu trả lời có được context hỗ trợ không? | Faithfulness |
| End-to-end | Có trả lời đúng và đáp ứng yêu cầu người dùng không? | Answer correctness, đánh giá con người |
| Vận hành — bổ sung | Hệ thống có dùng được ở quy mô thực không? | Latency p95, chi phí/query, lỗi, coverage |

Một câu trả lời có thể **faithful nhưng sai thực tế** nếu context sai/cũ; hoặc **đúng nhưng không faithful** nếu model dùng kiến thức sẵn có mà context không hỗ trợ. Context liên quan không đảm bảo chứa đủ thông tin. Vì thế cần đo nhiều chỉ số và kiểm tra lỗi thực tế.

### 6.2. Output correctness: LLM-as-a-judge

Khóa học dùng `LangChainStringEvaluator("qa", ...)` của LangSmith: đưa câu hỏi, prediction và reference answer vào evaluator; LLM chấm câu trả lời đúng/sai theo prompt. Ví dụ slide so sánh “Training and encoding” với “Retrieval and Generation”, kết quả là `INCORRECT`, score `0`.

- Chấm theo ý nghĩa linh hoạt hơn exact string match; reference cần đủ chính xác và bao phủ các cách trả lời hợp lệ.
- `temperature=0` làm giảm tính ngẫu nhiên nhưng **không bảo đảm** kết quả hoàn toàn deterministic hay đúng.
- Judge có thể thiên lệch, bỏ sót điều kiện, bị ảnh hưởng bởi cách diễn đạt hoặc gặp prompt injection trong dữ liệu. Cần rubric rõ ràng, ví dụ đối chứng và kiểm định với nhãn của người.
- Reference-based correctness khác faithfulness: reference dùng để đo đúng/sai; faithfulness kiểm tra câu trả lời có được retrieved context hỗ trợ.

Slide dùng `LangChainStringEvaluator` qua `.evaluator.evaluate_strings(prediction=..., reference=..., input=...)`. Một summary lược giản chữ ký gọi; API evaluator/integration thay đổi theo version, nên xem tài liệu của phiên bản cài đặt thay vì mặc định snippet cũ chạy được.

### 6.3. Ragas faithfulness

Khóa học mô tả faithfulness là tỉ lệ claim trong answer có thể suy ra từ context:

```text
Faithfulness = số claim được context hỗ trợ / tổng số claim được trích từ answer
```

Thường nằm trong `[0, 1]`; cao hơn là ít claim không có căn cứ trong context hơn theo evaluator. Ví dụ: câu trả lời có 4 claim, 3 claim được context hỗ trợ → điểm minh họa `3/4 = 0.75`. Kết quả phụ thuộc cách trích claim, judge và cách framework xử lý trường hợp không có claim; không mặc định điểm tuyệt đối luôn đáng tin.

Đầu vào cốt lõi: câu hỏi, answer và **đúng các context đã thực sự đưa cho model**. Ví dụ slide dùng `EvaluatorChain` với key `question`, `answer`, `contexts` và nhận `faithfulness: 1.0`. Điểm 1 chỉ nói các claim được đánh giá là được context hỗ trợ; nó không chứng minh context đúng, câu trả lời đầy đủ, hay đã trả lời đúng câu hỏi.

### 6.4. Ragas context precision

Context precision đánh giá các chunk được truy xuất có liên quan/hữu ích và được xếp hạng tốt như thế nào. Trong biến thể xếp hạng thường gặp:

```text
Precision@k = số chunk liên quan trong top-k / k
Context precision = Σ (Precision@k × relevance_k) / tổng số chunk liên quan trong danh sách
```

Ở đây `relevance_k` là 1 nếu chunk ở hạng `k` được đánh giá liên quan/hữu ích, ngược lại là 0. Đây là dạng **average precision trên danh sách retrieved**, không phải định nghĩa chung cho mọi biến thể/thư viện. Chỉ số thưởng việc đưa chunk liên quan lên cao; tiêu chí đánh nhãn và nguồn reference thay đổi theo metric/version.

Ví dụ retrieval có relevance `[1, 0, 1]`: `P@1=1`, `P@2=1/2`, `P@3=2/3`; context precision theo công thức trên là `(1 + 2/3)/2 ≈ 0.833`. Nếu `[0, 1, 1]` thì điểm thấp hơn dù cùng 2 chunk liên quan. Một metric dựa vào câu trả lời tham chiếu có thể chấm mức hữu ích theo reference thay vì chỉ so với query.

Slide gọi `context_precision` với `question`, `contexts`, `ground_truth`; nội dung `ground_truth` minh họa là câu trả lời tham chiếu, không nên mặc định nó là document gốc. Ragas có nhiều biến thể/API và tên trường thay đổi giữa các phiên bản; kiểm tra metric cụ thể để biết cần reference answer, reference context hay không cần reference. Slide cho kết quả gần `1`, không phải bảo đảm retrieval hoàn hảo. Context precision cao **không chứng minh recall cao**: chỉ trả về một chunk đúng có thể đạt precision cao nhưng bỏ sót bằng chứng cần thiết khác.

### 6.5. Retrieval metrics bổ sung

Giả sử có relevance label ở cấp chunk/document; cần định nghĩa rõ đơn vị đánh giá và tập evidence gold.

- **Recall@k** = số evidence gold tìm được trong top-k / tổng số evidence gold. Cho biết bỏ sót bao nhiêu; đòi hỏi gold tương đối đầy đủ. Với bài multi-hop, có thể cần thêm tỷ lệ query tìm đủ *tất cả* evidence.
- **Precision@k** = số kết quả liên quan trong top-k / `k` theo quy ước benchmark; nếu trả ít hơn `k`, cần công bố mẫu số/quy ước.
- **Hit rate@k** = tỷ lệ query có ít nhất một kết quả liên quan trong top-k. Dễ tính nhưng không chứng minh đã tìm đủ evidence.
- **MRR** = trung bình `1/rank` của kết quả liên quan đầu tiên; nếu không có kết quả liên quan thì reciprocal rank bằng 0. Không đo độ đầy đủ các kết quả tiếp theo.
- **nDCG@k** đánh giá ranking có xét vị trí và có thể hỗ trợ mức liên quan nhiều cấp; so sánh gain tích lũy đã chiết khấu với ranking lý tưởng.

Các thước đo trên phục vụ các câu hỏi khác nhau. Tăng `k` thường có cơ hội tăng recall nhưng cũng có thể tăng nhiễu, token và latency; không chắc cải thiện answer.

## 7. Quy trình cải thiện RAG có thể trình bày trong phỏng vấn

### 7.1. Xây tập đánh giá trước

1. Thu thập query đại diện theo nhu cầu thật: câu hỏi keyword/mã lỗi, paraphrase, code symbol, tiếng Việt/đa ngôn ngữ, multi-hop, tài liệu mới/cũ, câu không có đáp án và query cần phân quyền.
2. Với từng query, lưu reference answer hoặc rubric, evidence/source và version, relevance labels; có thể có nhiều câu trả lời/evidence hợp lệ. Không dùng dữ liệu nhạy cảm ngoài phạm vi cho phép.
3. Chia tập phát triển và tập kiểm thử độc lập; tránh để các câu gần trùng hoặc cùng tài liệu gây rò rỉ giữa các tập khi điều đó làm sai lệch mục tiêu đo.
4. Chạy baseline cố định: cùng corpus/snapshot, model, prompt, top-k và budget; lưu query, candidate, thứ tự/score, context cuối, answer, version và latency.
5. Đánh giá retrieval, faithfulness và correctness; đối chiếu một mẫu bằng người để kiểm tra judge và xác định nhóm lỗi.

### 7.2. Chẩn đoán theo triệu chứng

| Quan sát | Giả thuyết cần kiểm tra | Hướng thử nghiệm |
|---|---|---|
| Evidence đúng không trong top-k | Load thiếu, chunk sai, embedding/lexical mismatch, filter sai | Kiểm tra ingestion, chunk/metadata; thử BM25, dense hoặc hybrid; đo Recall@k |
| Evidence có trong candidate nhưng không vào context | Rerank, cutoff, trùng lặp, token budget | Kiểm tra ranking và context cuối; thay top-k/reranker/budget |
| Context chính xác nhưng answer bịa | Prompt, model, context quá nhiễu | Đo faithfulness, giảm nhiễu, cải thiện instruction/abstention, kiểm tra output |
| Faithfulness cao nhưng correctness thấp | Nguồn sai/cũ, reference sai hoặc answer thiếu | Kiểm tra version và chất lượng nguồn; đo correctness/completeness |
| Context precision cao nhưng vẫn thiếu ý | Recall thấp hoặc bài cần nhiều evidence | Đo gold evidence recall, thử hybrid, multi-hop và k phù hợp |
| Code answer sai chủ sở hữu method | Chunk mất class/import hoặc thiếu file liên quan | Language/AST-aware chunking, thêm symbol metadata, đánh giá liên file |
| Chất lượng tốt nhưng quá chậm/đắt | Context dài, nhiều retrieval/model call | Benchmark từng tầng, giới hạn candidate, batch/cache an toàn; đo lại chất lượng |

Đây là giả thuyết, không phải chẩn đoán chắc chắn. Thay đổi có kiểm soát, giữ các yếu tố khác cố định khi có thể; báo cáo chất lượng theo nhóm query cùng latency/chi phí. Xác nhận trên tập test chưa dùng để tuning trước khi triển khai.

### 7.3. Lưu ý production — bổ sung

- **Cập nhật/xóa:** version nguồn và index, cập nhật incremental, xóa chunk cũ và kiểm thử không truy xuất dữ liệu đã thu hồi.
- **Bảo mật:** filter theo tenant/ACL trước khi trả context; coi tài liệu truy xuất là dữ liệu không đáng tin, không phải instruction; bảo vệ secrets và log.
- **Quan sát:** ghi đủ trace để tái hiện nhưng hạn chế/redact PII, kiểm soát quyền và thời gian lưu log.
- **Abstention:** khi không đủ evidence hoặc không có quyền, hệ thống phải có đường từ chối phù hợp; đo cả câu trả lời được lẫn trường hợp cần từ chối.
- **Trích dẫn:** map câu trả lời về chunk/source/version; kiểm tra nguồn có thật sự hỗ trợ claim, không chỉ có citation xuất hiện.

## 8. Câu hỏi phỏng vấn và trả lời ngắn

**1. Vì sao language-aware chunking tốt hơn chia ký tự thuần cho code?**  
Nó ưu tiên ranh giới như class/function nên giảm mất cấu trúc; nhưng vẫn là heuristic và có thể cắt symbol lớn hoặc thiếu import/liên kết liên file.

**2. `chunk_size=500` có nghĩa là 500 token không?**  
Không mặc định. Đơn vị phụ thuộc splitter và hàm đo; recursive character splitter thường đo ký tự, còn `TokenTextSplitter` đo token theo encoding cấu hình.

**3. Chia chunk dưới context window đã đủ chưa?**  
Chưa. Prompt chứa nhiều chunk cùng instruction, question, history và output budget. Ngoài ra embedding model và LLM có thể có giới hạn/tokenizer khác nhau.

**4. Semantic splitting hoạt động như thế nào?**  
Tính embedding cho các đơn vị văn bản lân cận, đo thay đổi ngữ nghĩa và đặt breakpoint theo rule/threshold. Cần tính thêm chi phí embedding và kiểm soát chunk quá dài.

**5. Semantic threshold `0.8` có phải similarity 80%?**  
Không thể kết luận. Ý nghĩa phụ thuộc threshold type và implementation; `gradient` có thể dùng percentile của gradient khoảng cách, không phải similarity cố định.

**6. Dense và BM25 khác nhau thế nào?**  
Dense dùng vector học ngữ nghĩa; BM25 xếp hạng dựa trên term match, IDF, tần suất và độ dài. Dense thường tốt cho paraphrase, BM25 thường mạnh với identifier/từ hiếm.

**7. BM25 xử lý term xuất hiện nhiều lần ra sao?**  
Term frequency làm tăng điểm nhưng tăng bão hòa theo `k1`; document length normalization cũng ảnh hưởng điểm. BM25 không đơn giản là đếm keyword.

**8. Khi nào nên dùng hybrid?**  
Khi tập query vừa cần semantic matching vừa cần exact match, và benchmark cho thấy lợi ích xứng đáng. Dùng rank fusion/reranking thay vì tùy tiện cộng score khác thang.

**9. Precision cao có nghĩa retrieval tốt không?**  
Chưa đủ: có thể tìm vài đoạn rất liên quan nhưng bỏ sót evidence khác. Cần thêm recall và đánh giá end-to-end.

**10. Faithfulness khác correctness thế nào?**  
Faithfulness đo câu trả lời được context hỗ trợ; correctness đo câu trả lời đúng theo reference/thực tế. Nguồn sai có thể khiến answer faithful nhưng sai.

**11. `temperature=0` có loại bỏ hallucination và tính bất định của judge không?**  
Không. Nó chỉ có thể giảm biến thiên; model vẫn có thể sai, và hệ thống có thể không deterministic hoàn toàn.

**12. Nếu context precision cao nhưng answer sai, xử lý thế nào?**  
Kiểm tra context có đủ, đúng và cập nhật không; sau đó phân tích faithfulness, model, prompt và reference. Không kết luận ngay lỗi nằm ở generator.

**13. Tại sao overlap quá lớn có thể phản tác dụng?**  
Tăng dữ liệu trùng, index/embedding cost và khả năng top-k chứa các chunk gần giống nhau, làm giảm diversity của context.

**14. `k` lớn hơn có luôn tốt hơn?**  
Không. Nó có thể tăng cơ hội tìm bằng chứng nhưng cũng thêm nhiễu và chi phí, vượt budget hoặc làm model khó tập trung. Chọn bằng thực nghiệm.

**15. Trả lời câu hỏi không có trong tài liệu như thế nào?**  
Thiết kế và đánh giá khả năng abstain; kiểm tra độ đủ của evidence và quyền truy cập. Chỉ ghi “nếu không biết thì nói không biết” trong prompt không phải bảo đảm.

**16. Bạn sẽ đánh giá thay đổi chunking thế nào?**  
Giữ corpus và query cố định, so sánh phân bố chunk, retrieval metrics, faithfulness/correctness theo từng nhóm, latency và chi phí; kiểm tra trên tập test độc lập.

## 9. Checklist trước phỏng vấn

- [ ] Vẽ được hai pipeline indexing/query và xác định vị trí của loader, chunker, retriever, LLM, evaluator.
- [ ] Giải thích `Document.page_content`, metadata, `.load()`, `.split_documents()`, `.invoke()`.
- [ ] Nêu được giới hạn của Python language-aware splitter và khi nào cần AST.
- [ ] Phân biệt character/token/semantic splitting, tokenizer và tổng context budget.
- [ ] Giải thích BM25 saturation, document length normalization và hạn chế tokenization.
- [ ] So sánh dense, sparse, hybrid; hiểu `k`, fusion và reranking.
- [ ] Phân biệt relevance/precision/recall, faithfulness và correctness bằng ví dụ.
- [ ] Mô tả baseline, dữ liệu gold, chẩn đoán lỗi, test độc lập và trade-off chất lượng–chi phí–độ trễ.
- [ ] Đề cập ACL, bảo mật dữ liệu, prompt injection, versioning và trích dẫn khi bàn về production.

## 10. Ghi chú về phiên bản và phạm vi ví dụ

Slide và summary dùng các thế hệ API LangChain/Ragas khác nhau; ví dụ import cũ như `langchain.document_loaders` hoặc các wrapper evaluator cũ có thể không còn tương thích trong bản mới. Các đoạn code ở trên minh họa cách ghép thành phần theo API được nêu, chưa được xác nhận với một bộ phiên bản cụ thể; hãy pin dependency và kiểm thử trong môi trường dự án. Không đưa API key vào source. Bài học dùng mô hình OpenAI làm ví dụ, không có nghĩa RAG bắt buộc dùng nhà cung cấp này.
