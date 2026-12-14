# Working with Llama 3 — Tổng hợp kiến thức phỏng vấn AI Engineer

## 1. Phạm vi và cách dùng

Tài liệu này tổng hợp sáu bài học thuộc hai phần **Understanding LLMs and Llama** và **Using Llama Locally**: Llama 3, tham số sinh, chat roles, prompt, JSON và hội thoại nhiều lượt. Các phần *góc nhìn phỏng vấn* và *lưu ý production* là phân tích bổ sung, không mặc định là nội dung đã được chứng minh trong khóa học.

**Lộ trình ôn nhanh:** §2–5 cho nền tảng → §6–8 cho thực hành → §9–11 cho thiết kế production và phỏng vấn.

## 2. Llama 3 và suy luận cục bộ

### 2.1. Llama 3 là gì?

- **Llama 3** là một họ large language model (LLM) do Meta phát hành. Có thể dùng để tóm tắt, hỏi đáp, hỗ trợ lập trình và xử lý văn bản.
- LLM chia văn bản thành **token** và sinh câu trả lời theo kiểu tự hồi quy: dự đoán phân phối token tiếp theo dựa trên prompt và các token đã có; sau đó chọn token theo cấu hình giải mã và lặp lại. Token không nhất thiết tương đương một từ.
- Mô hình sinh câu trả lời có xác suất cao theo ngữ cảnh, **không mặc nhiên tra cứu nguồn, biết dữ liệu hiện tại hay bảo đảm sự thật**. Yêu cầu dữ liệu mới cần cung cấp dữ liệu hoặc kết nối nguồn đáng tin.
- Phân biệt **base model** với **instruction/chat model**: model đã được điều chỉnh để làm theo chỉ dẫn thường phù hợp chatbot hơn. Chọn đúng model, định dạng hội thoại và giấy phép cho ứng dụng.
- Llama thường được gọi là **open-weight**, không nên mặc định đồng nghĩa với open-source theo mọi định nghĩa. Quyền sử dụng và phân phối phụ thuộc giấy phép phiên bản cụ thể.

### 2.2. Tại sao chạy local?

| Tiêu chí | Chạy local/self-hosted | Dịch vụ API bên ngoài |
|---|---|---|
| Dữ liệu | Có thể giữ trong hạ tầng do mình kiểm soát | Phụ thuộc nhà cung cấp, cấu hình lưu trữ và hợp đồng |
| Chi phí | Không có phí API cho mỗi request nhưng có chi phí máy, điện, vận hành, nhân sự | Chi phí theo hợp đồng/mức dùng; giảm gánh vận hành hạ tầng model |
| Kiểm soát | Chọn model, runtime, cấu hình; có thể tùy biến theo giấy phép | Phụ thuộc model và tính năng nhà cung cấp |
| Hiệu năng | Phụ thuộc phần cứng, quantization, tải và context | Phụ thuộc dịch vụ, mạng và giới hạn |
| Bảo mật | Phải tự bảo vệ máy, model, log, mạng và quyền truy cập | Cần thẩm định bảo mật và cấu hình nhà cung cấp |

**Điểm phỏng vấn:** local không tự động bảo mật tuyệt đối hay rẻ hơn; cần so sánh tổng chi phí sở hữu, thông lượng, độ trễ, tính sẵn sàng và yêu cầu tuân thủ. “Local” ở đây bao gồm hạ tầng tự quản lý, không nhất thiết chỉ là laptop.

### 2.3. GGUF, quantization và `llama-cpp-python`

- **GGUF** là định dạng tệp model thường được dùng với hệ sinh thái `llama.cpp`. Không phải mọi bản phân phối Llama đều có sẵn ở GGUF; cần chọn tệp chuyển đổi từ nguồn tin cậy, phù hợp model và license.
- **Quantization** biểu diễn trọng số với độ chính xác thấp hơn, thường giảm bộ nhớ và có thể cải thiện tốc độ, đổi lại có thể giảm chất lượng. Ví dụ Q4 không có nghĩa tổng bộ nhớ khi chạy chỉ bằng đúng 4 bit × số tham số: còn metadata, KV cache, runtime và các phần khác.
- `llama-cpp-python` là Python binding của `llama.cpp`. Mức hỗ trợ CPU/GPU, chat template và structured output phụ thuộc phiên bản, cách build và model.
- Trước khi triển khai, đo thực tế: RAM/VRAM, tốc độ sinh token, thời gian tới token đầu tiên, chất lượng và mức tải đồng thời.

```bash
pip install llama-cpp-python
```

```python
from llama_cpp import Llama

llm = Llama(
    model_path="path/to/llama-3-instruct.gguf",  # thay bằng đường dẫn thực tế
    n_ctx=4096,
    verbose=False,
)

result = llm.create_completion(
    prompt="Liệt kê ba cách cải thiện trải nghiệm khách hàng.",
    max_tokens=128,
    temperature=0.2,
)
print(result["choices"][0]["text"])
```

Ví dụ cần model GGUF đã tải và máy đủ bộ nhớ. `n_ctx` là cấu hình context của runtime, không phải bảo đảm model hoạt động tốt ngoài giới hạn context được hỗ trợ; prompt, lịch sử và output cùng chiếm ngân sách context. Tùy phiên bản và phần cứng, cài đặt tăng tốc GPU có thể cần bước build riêng.

## 3. Điều khiển quá trình sinh

### 3.1. Bốn tham số quan trọng

| Tham số | Tác động chính | Đánh đổi/lưu ý |
|---|---|---|
| `temperature` | Điều chỉnh độ sắc của phân phối xác suất; thấp thường tập trung hơn, cao thường đa dạng hơn | Không bảo đảm đúng sự thật; miền giá trị và xử lý `0` tùy runtime |
| `top_k` | Giới hạn tập ứng viên vào tối đa k token có xác suất cao nhất | `top_k=1` thường tương đương chọn token có điểm cao nhất tại bước đó; không tạo ra tính đa dạng dù temperature cao |
| `top_p` | Giữ tập token nhỏ nhất có tổng xác suất đạt ngưỡng `p` (*nucleus sampling*) | Số token được giữ thay đổi theo phân phối tại từng bước; `p` nhỏ thường làm output ít đa dạng hơn |
| `max_tokens` | Giới hạn **tối đa** token được sinh | Không bảo đảm độ dài tối thiểu hoặc output hoàn chỉnh; có thể cắt giữa câu/JSON |

Trực giác temperature với `T > 0`: `p_i = softmax(logit_i / T)`. Các bộ lọc có thể được áp dụng kết hợp; **thứ tự và chi tiết phụ thuộc runtime**. Không nhầm tham số giải mã với trọng số được học của model.

Ví dụ phân phối token `A=0.50, B=0.30, C=0.15, D=0.05`:

- `top_k=2` giữ A và B, sau đó chuẩn hóa lại để sampling.
- Nếu chỉ áp dụng `top_p=0.80` trên phân phối đó, A và B vừa đạt 0.80 nên được giữ; số ứng viên có thể khác ở bước kế tiếp.
- `top_k=1` chỉ giữ A; nếu runtime chọn token có xác suất cao nhất thì thay đổi temperature không giúp sinh token B ở bước đó.

### 3.2. Chọn cấu hình như một kỹ sư

1. Xác định mục tiêu: tính nhất quán cho trích xuất hay đa dạng cho brainstorming.
2. Tạo tập kiểm thử đại diện, cố định model/template và thay đổi ít biến mỗi lần.
3. Với trích xuất, bắt đầu bằng temperature thấp và đo tỉ lệ đúng/schema; với sáng tạo, thử temperature/top-p cao hơn rồi kiểm tra chất lượng.
4. Chọn `max_tokens` đủ cho output và kiểm tra lý do kết thúc. `stop` hoặc EOS có thể dừng trước giới hạn.
5. Ghi phiên bản model/runtime, cấu hình, prompt, seed nếu có, dữ liệu và kết quả. Seed hoặc temperature thấp **không bảo đảm tái lập tuyệt đối** trên mọi backend và cấu hình.

Các tổ hợp trong bài học (`temperature=0.2, top_k=1, top_p=0.4, max_tokens=20` so với `0.8, 10, 0.9, 100`) chỉ minh họa; thay đổi nhiều biến cùng lúc không xác định được tham số nào tạo khác biệt và không phải cấu hình tối ưu phổ quát.

## 4. Completion, chat completion và vai trò

### 4.1. Hai cách gọi

| | Text completion | Chat completion |
|---|---|---|
| Input | Một chuỗi `prompt` | Danh sách message có `role`, `content` |
| API trong ví dụ | `llm.create_completion(...)` | `llm.create_chat_completion(...)` |
| Trích text | `result["choices"][0]["text"]` | `result["choices"][0]["message"]["content"]` |
| Phù hợp | Tiếp tục văn bản/prompt được tự định dạng | Chat model, vai trò và hội thoại nhiều lượt |

Với chat, runtime cần áp dụng **chat template đúng cho model**. Sử dụng template sai có thể khiến model không hiểu vai trò hoặc chất lượng giảm; xác minh metadata GGUF, cấu hình và tài liệu của phiên bản runtime.

```python
messages = [
    {"role": "system", "content": "Bạn là tư vấn viên. Trả lời ngắn gọn, nêu giả định."},
    {"role": "user", "content": "Làm thế nào cải thiện giữ chân khách hàng?"},
]
result = llm.create_chat_completion(
    messages=messages,
    temperature=0.2,
    max_tokens=256,
)
print(result["choices"][0]["message"]["content"])
```

### 4.2. Ý nghĩa các role

- **System:** đặt chỉ dẫn tổng quát, phong cách và ranh giới mong muốn cho assistant.
- **User:** chứa yêu cầu hay thông tin do người dùng cung cấp.
- **Assistant:** câu trả lời trước đây của model; cần đưa vào history khi muốn duy trì ngữ cảnh.
- Một số runtime hỗ trợ role/tool message khác, nhưng phải kiểm tra model và API thực tế.

System prompt là một lớp hướng dẫn, **không phải ranh giới bảo mật hoặc bảo đảm chống prompt injection**. Không đưa bí mật vào prompt với giả định model sẽ không tiết lộ; áp dụng kiểm soát quyền và xử lý dữ liệu không tin cậy ở tầng ứng dụng.

## 5. Prompting và điều khiển văn bản tự do

### 5.1. Prompt rõ ràng

Một prompt hữu ích mô tả **nhiệm vụ**, **dữ liệu/ngữ cảnh**, **ràng buộc**, **định dạng đầu ra** và cách xử lý khi thiếu thông tin. Càng cần tính xác thực, càng phải cung cấp nguồn dữ liệu và yêu cầu model chỉ dựa trên nguồn đó.

```text
NHIỆM VỤ: Tóm tắt ba xu hướng trong tài liệu dưới đây.
RÀNG BUỘC: Chỉ dùng dữ liệu được cung cấp; nếu thiếu, ghi "không đủ dữ liệu".
ĐẦU RA: Ba gạch đầu dòng, mỗi mục tối đa hai câu.
DỮ LIỆU:
<<<
{noi_dung_tai_lieu}
>>>
```

Dấu phân cách giúp phân biệt dữ liệu và chỉ dẫn nhưng **không loại bỏ prompt injection**. Không coi nội dung trong tài liệu của người dùng là chỉ dẫn đáng tin chỉ vì có delimiter.

### 5.2. Zero-shot và few-shot

- **Zero-shot:** giao nhiệm vụ không kèm ví dụ input-output. Nhanh, ít tốn context; phù hợp tác vụ rõ ràng.
- **Few-shot:** đưa một vài ví dụ đại diện về input-output để minh họa cách làm và format. Có thể cải thiện tính nhất quán, nhưng tăng token/độ trễ và có thể khiến model bắt chước sai lệch của ví dụ.
- Chọn ví dụ đúng nhãn, có ca khó và không chứa dữ liệu nhạy cảm; đánh giá trên dữ liệu riêng chưa xuất hiện trong prompt. Ví dụ không biến thông tin được bịa thành dữ liệu thực.

```text
Phân loại phản hồi thành POSITIVE hoặc NEGATIVE.
Ví dụ:
Input: "Giao hàng nhanh." -> POSITIVE
Input: "Sản phẩm bị hỏng." -> NEGATIVE
Input: "Hỗ trợ rất nhiệt tình." ->
```

### 5.3. Stop sequence

`stop=["Q:"]` yêu cầu runtime ngừng sinh khi gặp chuỗi đó, ví dụ để tránh model tự tiếp tục sang câu hỏi kế. Đây là **chuỗi dừng**, không phải “stop word” trong tiền xử lý NLP. Nó có thể xuất hiện hợp lệ trong nội dung và làm cắt sớm, kể cả trong JSON; kiểm tra hành vi cụ thể của runtime và không dùng như cơ chế bảo mật hay xác thực.

## 6. Structured output và JSON

### 6.1. Từ văn bản đến dữ liệu dùng được

Output tự do dễ đọc nhưng khó tiêu thụ tự động. JSON và schema giúp xác định contract cho dashboard hoặc pipeline:

1. Chỉ định model trả về JSON; nếu runtime hỗ trợ, bật chế độ JSON/constrained decoding.
2. Định nghĩa schema: field, kiểu dữ liệu, field bắt buộc và ràng buộc.
3. Parse và validate ở ứng dụng; kiểm tra cả nghiệp vụ và provenance.
4. Xử lý tường minh lỗi parse/schema, bị cắt do giới hạn token, timeout và nguồn thiếu; có thể retry có giới hạn hoặc chuyển người kiểm tra.

**Ba cấp độ khác nhau:** JSON hợp lệ về cú pháp ≠ đúng schema ≠ đúng sự thật/nghiệp vụ. Constrained decoding và schema không xác minh một con số được model sinh ra có thật.

### 6.2. Ví dụ JSON có schema

Đoạn sau dùng cú pháp `response_format` dạng dictionary như trong tài liệu `llama-cpp-python`; kiểm tra hỗ trợ của phiên bản đang cài và model cụ thể. Không dùng chuỗi `"json_object"` thay cho dictionary trong ví dụ này. Trong JSON Schema, số thập phân có kiểu `"number"`, **không phải** `"float"`.

```python
import json
import math

sales_schema = {
    "type": "object",
    "properties": {
        "product": {"type": "string"},
        "category": {"type": "string"},
        "sales_growth_pct": {"type": "number"},
    },
    "required": ["product", "category", "sales_growth_pct"],
    "additionalProperties": False,
}

result = llm.create_chat_completion(
    messages=[
        {
            "role": "system",
            "content": "Trích xuất dữ liệu đã cho và chỉ trả về JSON.",
        },
        {
            "role": "user",
            "content": (
                "Sản phẩm: Trà A; danh mục: đồ uống; "
                "tăng trưởng doanh số: 12.5%. Trả về product, category, "
                "sales_growth_pct."
            ),
        },
    ],
    response_format={"type": "json_object", "schema": sales_schema},
    temperature=0.0,
    max_tokens=128,
)

choice = result["choices"][0]
if choice.get("finish_reason") == "length":
    raise ValueError("JSON có thể bị cắt do max_tokens")
content = choice["message"]["content"]
if not isinstance(content, str):
    raise ValueError("Model không trả về nội dung JSON dạng chuỗi")
data = json.loads(content)

# Kiểm tra contract ở ứng dụng, kể cả khi runtime hỗ trợ schema.
if (
    not isinstance(data, dict)
    or set(data) != {"product", "category", "sales_growth_pct"}
    or not isinstance(data["product"], str)
    or not isinstance(data["category"], str)
    or isinstance(data["sales_growth_pct"], bool)
    or not isinstance(data["sales_growth_pct"], (int, float))
    or not math.isfinite(data["sales_growth_pct"])
):
    raise ValueError("Output không khớp schema mong đợi")
print(data)
```

Trong production, nên dùng bộ validate JSON Schema/Pydantic phù hợp contract thực tế, quy định rõ đơn vị, miền giá trị, giá trị thiếu và chính sách retry. Ví dụ chỉ minh họa trích xuất từ dữ liệu giả định; không phải báo cáo doanh số thị trường thực.

## 7. Hội thoại nhiều lượt và quản lý context

### 7.1. Cách hoạt động

Mỗi lượt, ứng dụng tạo danh sách gồm system message, các lượt user/assistant trước đó và user message mới. Model dựa trên context được gửi, không tự có trí nhớ dài hạn đáng tin giữa các request. Sau khi nhận output thành công, lưu cả lượt user lẫn assistant theo đúng thứ tự.

```python
class Conversation:
    def __init__(self, model, system_prompt):
        self.model = model
        self.history = [{"role": "system", "content": system_prompt}]

    def create_completion(self, user_text):
        user_message = {"role": "user", "content": user_text}
        result = self.model.create_chat_completion(
            messages=self.history + [user_message],
            max_tokens=256,
            temperature=0.2,
        )
        choice = result["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("Câu trả lời bị cắt do max_tokens")
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Model không trả về nội dung văn bản")
        self.history.extend([
            user_message,
            {"role": "assistant", "content": content},
        ])
        return content


conversation = Conversation(llm, "Bạn là trợ lý lập kế hoạch du lịch.")
print(conversation.create_completion("Gợi ý điểm đến ở Pháp cho chuyến cuối tuần."))
print(conversation.create_completion("Còn ở Tây Ban Nha thì sao?"))
```

Ví dụ này chỉ lưu trong bộ nhớ của tiến trình, không có persistence, token trimming hay đồng bộ truy cập. Chỉ cập nhật history sau khi nhận kết quả hợp lệ để lỗi không làm lưu một lượt user dang dở.

### 7.2. Khi hội thoại dài

- Tổng token của system, history, câu hỏi, template và output phải nằm trong giới hạn hiệu dụng. Chừa ngân sách cho output; đếm bằng tokenizer/template tương ứng thay vì đếm từ.
- Chiến lược: giữ system + các lượt gần nhất; tóm tắt các lượt cũ; hoặc truy xuất thông tin liên quan từ bộ nhớ ngoài. Tóm tắt có thể mất chi tiết và thêm sai lệch; kiểm tra với bài toán thực.
- Mỗi người dùng/phiên cần history riêng, kiểm soát truy cập, mã hóa và chính sách retention/xóa phù hợp. Lưu ý PII trong prompt, response và log.
- Nếu nhiều request cùng sửa một history, cần cơ chế đồng bộ hoặc versioning. Tránh lưu trạng thái chưa hoàn chỉnh khi timeout/retry.

## 8. Quy trình xây dựng ứng dụng Llama local

1. **Xác định bài toán:** ví dụ trích xuất sản phẩm từ văn bản, yêu cầu dữ liệu không rời hệ thống, output đúng schema.
2. **Chọn model và runtime:** instruct model, giấy phép phù hợp, GGUF đáng tin, phiên bản `llama-cpp-python`, chat template và giới hạn context.
3. **Đo baseline:** bộ test đại diện có nhãn; đánh giá độ chính xác, lỗi schema, độ trễ, thông lượng, RAM/VRAM và chi phí.
4. **Thiết kế prompt:** phân biệt chỉ dẫn và input không tin cậy, có xử lý thiếu dữ liệu. Thử zero-shot trước, few-shot khi có bằng chứng cải thiện.
5. **Định nghĩa contract:** JSON/schema, validate cú pháp và nghiệp vụ, phân biệt dữ liệu thực và giả định.
6. **Tune có kiểm soát:** temperature/top-k/top-p/max_tokens, quantization và context; thay đổi có hệ thống rồi so với baseline.
7. **Xử lý lỗi và vận hành:** timeout, quá tải, output bị cắt/sai định dạng, logging an toàn, kiểm soát truy cập và giám sát.
8. **Đánh giá lại khi thay đổi:** model, quantization, runtime, template hoặc prompt đều có thể làm thay đổi output.

## 9. Kiểm thử và đánh giá

| Nhóm | Cần đo hoặc kiểm tra |
|---|---|
| Chất lượng tác vụ | Accuracy/F1 cho phân loại hoặc trích xuất có nhãn; đối chiếu dữ kiện và đánh giá con người khi cần |
| Đầu ra | Tỉ lệ parse JSON, tỉ lệ hợp lệ schema, field thiếu/sai kiểu, kết thúc vì `length` |
| Hội thoại | Tham chiếu qua nhiều lượt, cô lập phiên, không làm hỏng history sau lỗi, hành vi khi gần giới hạn context |
| Độ tin cậy | Timeout, input rỗng/dài, nguồn thiếu, lỗi model, retry có giới hạn và không ghi nhận thành công giả |
| Hiệu năng | p50/p95 latency, thời gian tới token đầu, token/giây, throughput và bộ nhớ dưới tải đại diện |
| An toàn | PII trong log, input chứa chỉ dẫn độc hại, phân quyền và kiểm soát nguồn model |

Không chọn model chỉ theo một ví dụ ấn tượng. Dùng cùng tập dữ liệu, điều kiện phần cứng, prompt và phương pháp đo khi so sánh; báo cáo cả chất lượng lẫn chi phí/độ trễ.

## 10. Câu hỏi phỏng vấn và ý trả lời

1. **Vì sao chọn Llama local thay vì API?** Khi cần kiểm soát dữ liệu, model hoặc môi trường. Đổi lại phải tự chịu chi phí hạ tầng, vận hành, bảo mật và tối ưu hiệu năng; quyết định dựa trên benchmark và chính sách dữ liệu.
2. **Llama có truy cập thông tin mới nhất không?** Không mặc định. Model sinh token theo ngữ cảnh và kiến thức trong trọng số; cần cung cấp dữ liệu mới hoặc kết nối nguồn bên ngoài và kiểm chứng.
3. **GGUF là gì? Quantization có tác động gì?** GGUF là định dạng dùng phổ biến với `llama.cpp`; quantization thường giảm bộ nhớ và có thể tăng tốc, nhưng có nguy cơ giảm chất lượng. Đo trên phần cứng và tác vụ thực.
4. **Temperature khác top-k, top-p thế nào?** Temperature thay đổi độ tập trung phân phối; top-k giới hạn số ứng viên; top-p giới hạn tập theo tổng xác suất. Chúng tương tác và không thay thế đánh giá.
5. **`top_k=1` với temperature cao sẽ sáng tạo hơn?** Thông thường không tại bước chọn token: chỉ một ứng viên còn lại. Chi tiết sampling vẫn phụ thuộc runtime.
6. **Temperature thấp có bảo đảm đúng và tái lập?** Không. Output vẫn có thể sai; tính tái lập còn phụ thuộc seed, backend, phần cứng, phiên bản và thuật toán.
7. **Completion khác chat completion?** Completion nhận prompt và thường trả `choices[0].text`; chat nhận message có role và thường trả `choices[0].message.content`. Cần chat template đúng model.
8. **System, user, assistant dùng làm gì?** System hướng dẫn hành vi, user đưa yêu cầu, assistant biểu diễn câu trả lời trước đó. Không coi system prompt là lớp kiểm soát an ninh duy nhất.
9. **Khi nào dùng zero-shot/few-shot?** Zero-shot khi yêu cầu rõ và cần tiết kiệm token; few-shot khi ví dụ giúp làm rõ nhãn/format. Xác minh hiệu quả trên test set độc lập.
10. **Stop sequence giải quyết gì?** Ngừng sinh khi gặp chuỗi định trước; có thể cắt output hợp lệ và không thay thế validation.
11. **JSON mode có bảo đảm dữ liệu đúng?** Không. Cần phân biệt cú pháp JSON, tuân thủ schema và tính đúng nghiệp vụ; vẫn parse, validate, kiểm tra nguồn và xử lý lỗi.
12. **Làm sao model nhớ lượt trước?** Ứng dụng gửi lại history có cấu trúc; lưu user và assistant sau lượt thành công, giới hạn token và bảo vệ dữ liệu từng phiên.
13. **Context đầy thì làm gì?** Chừa chỗ cho output, cắt lượt cũ theo chính sách, tóm tắt hoặc truy xuất bộ nhớ; kiểm thử việc mất ngữ cảnh và tránh vượt context model.
14. **`max_tokens` quá thấp gây gì?** Output có thể bị cắt, đặc biệt JSON; kiểm tra `finish_reason`, không âm thầm coi kết quả bị cắt là thành công.
15. **Thiết kế đánh giá production ra sao?** Bộ test đại diện, metric chất lượng và schema, kiểm thử nhiều lượt/lỗi/bảo mật, cộng benchmark latency, throughput và bộ nhớ; theo dõi khi phiên bản thay đổi.

## 11. Những nhầm lẫn cần tránh

- “Chạy local là miễn phí và an toàn tuyệt đối” → không tính phí API không loại bỏ chi phí hạ tầng; bảo mật vẫn do hệ thống quyết định.
- “Llama là open-source theo mọi nghĩa” → kiểm tra license; gọi open-weight chính xác hơn khi nói về trọng số được phát hành.
- “Token = từ” → token có thể là phần của từ, dấu câu hoặc đơn vị khác.
- “Model luôn chọn từ xác suất cao nhất” → chỉ đúng trong một số chiến lược giải mã; sampling có thể chọn token khác.
- “Temperature thấp/JSON hợp lệ đồng nghĩa dữ kiện đúng” → không đúng; phải đánh giá và xác minh nguồn.
- “Schema là bảo đảm hoàn toàn” → còn lỗi triển khai, output bị cắt và lỗi nghiệp vụ; validate ở ứng dụng.
- “Model tự nhớ mọi request” → context phải được quản lý và gửi lại, trừ khi hệ thống có cơ chế trạng thái riêng được thiết kế rõ.
- Summary của khóa có ví dụ hội thoại dùng danh sách chuỗi và ví dụ JSON format dạng chuỗi; không sao chép máy móc: ví dụ trong tài liệu này dùng message dictionary và `response_format` dạng dictionary theo API minh họa. Kiểm tra phiên bản thư viện trước khi chạy.

## 12. Nguồn học và tài liệu tham khảo

Các liên kết sau bao phủ toàn bộ sáu bài học; mỗi bài có summary, transcript và slide. Ba bản `chapter1` là bản trùng nội dung với nhau; tương tự ba bản `chapter2`.

1. [What is Llama? — summary](./1.%20Understanding%20LLMs%20and%20Llama/1.What%20is%20Llama%3F/Summary.txt), [transcript](./1.%20Understanding%20LLMs%20and%20Llama/1.What%20is%20Llama%3F/Transcript.txt), [slide chương 1](./1.%20Understanding%20LLMs%20and%20Llama/1.What%20is%20Llama%3F/chapter1.pdf).
2. [Tuning Llama 3 parameters — summary](./1.%20Understanding%20LLMs%20and%20Llama/2.Tuning%20Llama%203%20parameters/Summary.txt), [transcript](./1.%20Understanding%20LLMs%20and%20Llama/2.Tuning%20Llama%203%20parameters/Transcript.txt), [slide](./1.%20Understanding%20LLMs%20and%20Llama/2.Tuning%20Llama%203%20parameters/chapter1%20%281%29.pdf).
3. [Assigning chat roles — summary](./1.%20Understanding%20LLMs%20and%20Llama/3.Assigning%20chat%20roles/Summary.txt), [transcript](./1.%20Understanding%20LLMs%20and%20Llama/3.Assigning%20chat%20roles/Transcript.txt), [slide](./1.%20Understanding%20LLMs%20and%20Llama/3.Assigning%20chat%20roles/chapter1.pdf).
4. [Guiding unstructured responses — summary](./2.%20Using%20Llama%20Locally/1.Guiding%20unstructured%20responses/Summary.txt), [transcript](./2.%20Using%20Llama%20Locally/1.Guiding%20unstructured%20responses/Transcript.txt), [slide chương 2](./2.%20Using%20Llama%20Locally/1.Guiding%20unstructured%20responses/chapter2.pdf).
5. [Generating structured output — summary](./2.%20Using%20Llama%20Locally/2.Generating%20structured%20output/Summary.txt), [transcript](./2.%20Using%20Llama%20Locally/2.Generating%20structured%20output/Transcript.txt), [slide](./2.%20Using%20Llama%20Locally/2.Generating%20structured%20output/chapter2%20%281%29.pdf).
6. [Building conversations — summary](./2.%20Using%20Llama%20Locally/3.Building%20conversations/Summary.txt), [transcript](./2.%20Using%20Llama%20Locally/3.Building%20conversations/Transcript.txt), [slide](./2.%20Using%20Llama%20Locally/3.Building%20conversations/chapter2.pdf).

Tham khảo thêm để kiểm tra API và điều kiện sử dụng theo phiên bản hiện tại:

- [llama-cpp-python documentation](https://llama-cpp-python.readthedocs.io/en/latest/) — cài đặt, chat completion và JSON mode.
- [llama.cpp repository](https://github.com/ggml-org/llama.cpp) — runtime và hệ sinh thái GGUF.
- [Meta Llama](https://www.llama.com/) — model, điều khoản và tài liệu chính thức.
- [JSON Schema reference](https://json-schema.org/understanding-json-schema/) — định nghĩa và xác thực schema.
