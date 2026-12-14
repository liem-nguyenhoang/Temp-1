# Ôn phỏng vấn AI Engineer: Developing AI Systems with the OpenAI API

## 1. Phạm vi và cách dùng tài liệu

Tài liệu tổng hợp ba chương của khóa học: thiết kế lời gọi API end-to-end, function calling, và các thực hành production. Nội dung được đối chiếu với transcript, summary và slide PDF của từng bài; các slide cùng chương là các bản sao của cùng một bộ slide. Mục tiêu là hiểu bản chất, trade-off và cách giải thích khi phỏng vấn, không chỉ ghi nhớ cú pháp.

> **Lưu ý về phiên bản:** Khóa học chủ yếu dùng Chat Completions và `gpt-4o-mini`. API, tên model, tính năng, hạn mức và giá có thể thay đổi. Code dưới đây minh họa theo giao diện Python SDK kiểu `OpenAI()`/Chat Completions; hãy kiểm tra phiên bản SDK, khả năng của model và tài liệu chính thức trước khi chạy. Các phần ghi “mở rộng” là phân tích bổ sung, không phải khẳng định khóa học đã dạy chi tiết.

### Sơ đồ kiến thức

```text
Yêu cầu người dùng
    ↓ xác thực, giới hạn, kiểm tra đầu vào / moderation
Lời gọi model: instructions + input + schema + tùy chọn tools
    ↓
Trả lời trực tiếp ──────────────────────────────────┐
hoặc đề xuất tool call → validate/authorize → chạy tool
                           ↓                       │
                  đưa kết quả về model             │
                           ↓                       │
                    model tạo câu trả lời          │
    ←──────────────────────────────────────────────┘
    ↓ kiểm tra schema, nghiệp vụ, moderation đầu ra
Trả kết quả / báo lỗi + ghi nhận số liệu + đánh giá liên tục
```

**Thông điệp quan trọng:** Một API call thành công không đồng nghĩa với một sản phẩm AI đáng tin cậy. Production cần đồng thời xử lý độ đúng, an toàn, lỗi, chi phí, độ trễ và vận hành.

---

## 2. Thiết kế lời gọi API cho ứng dụng end-to-end

### 2.1. Từ demo đến production

Một demo tối giản tạo client, gửi model và messages, rồi đọc `response.choices[0].message.content`. Với production, cần xác định thêm:

1. **Hợp đồng đầu vào/đầu ra:** thông tin nào bắt buộc, schema nào được phép, xử lý trường thiếu thế nào.
2. **Độ tin cậy:** timeout, phân loại lỗi, retry có giới hạn, phương án khi dịch vụ phụ thuộc không khả dụng.
3. **An toàn:** kiểm soát nội dung và quyền truy cập, hạn chế dữ liệu nhạy cảm, bảo vệ khóa.
4. **Tích hợp:** dữ liệu có cấu trúc, tương tác API/tool, kiểm tra đầu ra trước khi sử dụng.
5. **Đánh giá và vận hành:** test trường hợp thường gặp/lỗi, theo dõi chất lượng, chi phí, latency, tỷ lệ lỗi.

### 2.2. Request và response

Các thành phần quan trọng trong ví dụ Chat Completions của khóa học:

| Thành phần | Ý nghĩa |
|---|---|
| Client | Quản lý giao tiếp với API và xác thực. Đọc key từ môi trường server, không hard-code. |
| `model` | Chọn model phù hợp chất lượng, latency, giá và khả năng hỗ trợ tính năng. |
| `messages` | Danh sách thông điệp có vai trò và nội dung; instruction định hướng hành vi, user cung cấp yêu cầu. |
| `response_format` | Chỉ định dạng trả lời được endpoint/model hỗ trợ; khóa học minh họa JSON mode. |
| `tools`, `tool_choice` | Khai báo công cụ và cách model được phép chọn công cụ. |
| `choices[0].message` | Message được model trả về; có thể là `content` hoặc chứa `tool_calls`. Không mặc định luôn có văn bản thông thường. |
| `finish_reason` | Tín hiệu lý do kết thúc, ví dụ tool call hoặc bị giới hạn; kiểm tra theo hợp đồng endpoint. |

Ví dụ JSON mode theo phong cách khóa học:

```python
import json
from openai import OpenAI

client = OpenAI()  # Đọc OPENAI_API_KEY từ môi trường.

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Trả về JSON với khóa trees."},
        {"role": "user", "content": "Liệt kê 5 cây và tên khoa học dưới dạng JSON."},
    ],
    response_format={"type": "json_object"},
)
message = response.choices[0].message
if message.content is None:
    raise ValueError("Model không trả về nội dung JSON")
trees = json.loads(message.content)
```

Code này chỉ minh họa định dạng; ứng dụng thật còn phải xử lý refusal, output bị cắt, lỗi parse và xác thực schema/nghiệp vụ. `trees` có thể là JSON hợp lệ nhưng vẫn có sai sót, thiếu trường hoặc sai số lượng.

### 2.3. JSON mode, Structured Outputs và function calling

| Cách tiếp cận | Phù hợp khi | Điều không được suy diễn |
|---|---|---|
| Prompt yêu cầu JSON | Demo hoặc tác vụ ít ràng buộc | Không đảm bảo JSON hay schema hợp lệ. |
| JSON mode | Cần JSON parse được; vẫn cần nêu yêu cầu JSON trong prompt và xử lý các trường hợp đặc biệt. | Không đảm bảo đúng các key, kiểu, số lượng hay tính đúng thực tế. |
| Structured Outputs với JSON Schema, nếu model/endpoint hỗ trợ | Cần câu trả lời theo schema xác định, ví dụ extraction trả về cho ứng dụng. | Schema hợp lệ không đảm bảo sự thật, quyền truy cập, hay xử lý được refusal/truncation. |
| Function/tool calling | Model cần đề xuất sử dụng một khả năng/hành động do ứng dụng định nghĩa; cũng được khóa học dùng để extraction. | Model không tự chạy hàm ứng dụng và schema không thay thế validation/authorization. |

**Điểm phỏng vấn:** Nếu chỉ cần dữ liệu có schema, ưu tiên cân nhắc Structured Outputs; nếu cần truy cập dữ liệu hoặc thực hiện hành động qua code ứng dụng, dùng tool calling. Cả hai vẫn cần xử lý lỗi và kiểm tra ngữ nghĩa. Không nhầm tool schema với hàm đã thực thi.

---

## 3. Xử lý lỗi, rate limit và batching

### 3.1. Phân loại lỗi và phản ứng

Tên exception cụ thể phụ thuộc phiên bản SDK. Ví dụ trong khóa học:

| Tình huống | Ví dụ exception | Hướng xử lý |
|---|---|---|
| Kết nối / timeout / lỗi server | `APIConnectionError`, `APITimeoutError`, `InternalServerError` | Kiểm tra mạng, timeout; retry có backoff cho lỗi tạm thời; cảnh báo nếu kéo dài. |
| Giới hạn tốc độ | `RateLimitError` | Xác định rate limit hay quota/billing; điều tiết lưu lượng, retry có giới hạn khi phù hợp; không retry vô hạn khi hết quota. |
| Xung đột | `ConflictError` | Kiểm tra nguyên nhân và ngữ cảnh operation; không coi mọi conflict là rate limit. Retry chỉ khi operation và lỗi cho phép. |
| Xác thực | `AuthenticationError` | Kiểm tra key, quyền, cấu hình/rotation; báo lỗi vận hành, không lặp lại cùng key sai. |
| Request sai | `BadRequestError` | Kiểm tra schema, role, tham số, giới hạn input; sửa request thay vì retry y nguyên. |
| Không tìm thấy tài nguyên/model | Ví dụ `NotFoundError` | Kiểm tra model, quyền và vòng đời model; model bị ngừng hỗ trợ cần thay thế/test lại. |

Ở biên hệ thống có thể log exception không mong đợi, trả thông báo an toàn và báo lỗi rõ ràng; tránh nuốt lỗi hoặc giả vờ thành công. Không log key, toàn bộ prompt hay dữ liệu cá nhân nếu không có cơ sở và kiểm soát phù hợp.

### 3.2. Rate limit

- **Requests per minute (RPM):** quá nhiều request trong khoảng thời gian.
- **Tokens per minute (TPM):** tổng lượng token được tính theo hạn mức vượt ngưỡng. Quy tắc tính cụ thể tùy endpoint/model và cấu hình.
- **Context window:** giới hạn token trên một request, khác với TPM; phải dự trù cả input, output và phần overhead theo API.
- Hạn mức thực tế có thể theo model, project, organization hoặc các chiều khác: xem dashboard và tài liệu thay vì giả định một con số cố định.

**Cách giảm áp lực:**

1. Giới hạn concurrency và điều tiết tốc độ theo quota; xếp hàng hoặc làm chậm producer.
2. Retry lỗi tạm thời bằng **exponential backoff + jitter**, giới hạn số lần/thời gian; tuân thủ `Retry-After` nếu có và phù hợp.
3. Nếu vướng RPM, cân nhắc gom nhiều item độc lập vào một request; nếu vướng TPM/context, giảm token, chia nhỏ, hoặc giảm throughput.
4. Rút gọn prompt/lịch sử, giới hạn output phù hợp; đo token thay vì chỉ đếm ký tự.
5. Dùng cache khi kết quả và dữ liệu cho phép, chú ý quyền truy cập và độ mới.

Ví dụ đếm token của một chuỗi bằng `tiktoken`:

```python
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o-mini")
prompt_tokens = len(encoding.encode("Hãy tóm tắt nội dung sau."))
print(prompt_tokens)
```

Đây **không nhất thiết là tổng token thực tế của request**: còn cấu trúc message, tools/schema và output. Cần so sánh với usage do API trả về và xử lý trường hợp thư viện chưa nhận diện model.

### 3.3. Retry đúng cách

Khóa học dùng Tenacity với `wait_random_exponential` và `stop_after_attempt`. Ví dụ cấu hình có chọn lọc:

```python
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

@retry(
    retry=retry_if_exception_type(
        (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
    ),
    wait=wait_random_exponential(min=1, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
def request_with_retry(client, messages):
    return client.chat.completions.create(model="gpt-4o-mini", messages=messages)
```

Ví dụ chỉ minh họa chính sách chung: cần phân biệt quota với rate limit tạm thời, đặt deadline tổng, xem SDK có retry mặc định để tránh nhân số lần retry, và log/giám sát sau khi thất bại. Timeout có thể xảy ra sau khi phía server đã xử lý; với thao tác có side effect phải có idempotency/deduplication thích hợp, không retry mù quáng.

### 3.4. Hai nghĩa của “batching”

- **Gom nhiều item trong một prompt/request:** cách khóa học minh họa bằng nhiều quốc gia và thủ đô. Có thể giảm số request nhưng vẫn tiêu thụ token, tăng kích thước context, nguy cơ bỏ sót hoặc trộn kết quả, khó retry từng item và có thể tăng latency. Dùng ID cho từng item, yêu cầu một kết quả/ID, kiểm tra thiếu/trùng.
- **Batch API bất đồng bộ:** một cơ chế API riêng để gửi tập request độc lập, không phải chỉ là nối nhiều câu vào prompt. Phù hợp xử lý offline khi chấp nhận độ trễ; giới hạn, giá, endpoint hỗ trợ và thời gian hoàn thành cần kiểm tra tài liệu hiện hành.

---

## 4. Function calling: từ ngôn ngữ tự nhiên đến hành động

### 4.1. Bản chất và use case

Function calling cho model biết danh sách hàm có sẵn qua **tên, mô tả và JSON Schema của arguments**. Model có thể đề xuất gọi một hoặc nhiều hàm với arguments; **ứng dụng** là bên kiểm tra và thực thi chúng.

Ví dụ trong khóa học:

- Trích xuất chức danh và địa điểm từ mô tả tuyển dụng.
- Chọn chức năng chatbot thương mại điện tử: catalog, FAQ, v.v.
- Trích keyword từ sở thích và gọi API bảo tàng để tìm tác phẩm.
- Diễn giải yêu cầu điều khiển đèn thông minh — cần xác thực, phân quyền và an toàn cho thiết bị thật.

### 4.2. Vòng đời tool call đầy đủ

1. Ứng dụng khai báo tools, gửi messages và tùy chọn chọn tool.
2. Model trả lời trực tiếp hoặc trả `tool_calls`; mỗi call có ID, tên hàm và arguments dạng chuỗi JSON.
3. Backend parse arguments, kiểm tra schema và quy tắc nghiệp vụ, xác thực người dùng, kiểm tra quyền, ràng buộc tài nguyên và/hoặc yêu cầu xác nhận.
4. Backend dispatch qua allowlist tới code đã định nghĩa, chạy hàm với timeout và xử lý lỗi.
5. Thêm assistant message chứa các tool call vào lịch sử; trả từng kết quả dưới dạng message `role="tool"` gắn đúng `tool_call_id`.
6. Gọi model tiếp với lịch sử đã cập nhật; model dùng kết quả để trả lời hoặc có thể đề xuất thêm tool calls.
7. Giới hạn số vòng, số tool calls, thời gian và chi phí; kiểm tra output trước khi trả người dùng.

Không bắt buộc vòng cuối nếu ứng dụng chỉ dùng tool call để extraction hoặc trực tiếp hiển thị kết quả tool. Tool output cũng là dữ liệu có thể không đáng tin cậy.

### 4.3. Ví dụ schema và xử lý tool call

Ví dụ dưới đây dùng một tool local chỉ đọc, schema nghiêm ngặt và một vòng thực thi. Nó là ví dụ học tập; cần model/SDK hỗ trợ `strict`, xử lý timeout, moderation và chính sách dữ liệu khi triển khai thật.

```python
import json
from openai import OpenAI

client = OpenAI()
tools = [{
    "type": "function",
    "function": {
        "name": "lookup_timezone",
        "description": "Tra cứu múi giờ của thành phố được hỗ trợ.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Tên thành phố"},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}]

def lookup_timezone(city: str) -> dict:
    zones = {"San Francisco": "America/Los_Angeles", "Hanoi": "Asia/Ho_Chi_Minh"}
    if city not in zones:
        return {"error": "Thành phố chưa được hỗ trợ."}
    return {"city": city, "timezone": zones[city]}

messages = [{"role": "user", "content": "Múi giờ của Hanoi là gì?"}]
first = client.chat.completions.create(
    model="gpt-4o-mini", messages=messages, tools=tools, tool_choice="auto"
)
assistant_message = first.choices[0].message
calls = assistant_message.tool_calls or []

if not calls:
    print(assistant_message.content or "Không có câu trả lời.")
else:
    messages.append(assistant_message)
    for call in calls:
        if call.type != "function" or call.function.name != "lookup_timezone":
            raise ValueError("Tool không được phép")
        args = json.loads(call.function.arguments)
        if set(args) != {"city"} or not isinstance(args["city"], str):
            raise ValueError("Arguments không hợp lệ")
        result = lookup_timezone(args["city"])
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result, ensure_ascii=False),
        })

    final = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages
    )
    print(final.choices[0].message.content or "Không có câu trả lời.")
```

Điểm cần hiểu:

- `parameters` là JSON Schema: thường có `type: object`, `properties`, `required`; không đặt `job`/`location` trực tiếp dưới `parameters` như một số đoạn summary giản lược.
- `strict` và các yêu cầu schema phụ thuộc model/endpoint; kiểm tra tài liệu. Dù strict, vẫn validate dữ liệu và kiểm tra ngữ nghĩa/quyền.
- `arguments` là JSON text, cần parse. Không dùng `eval` hoặc gọi tên hàm tùy ý từ model.
- Luôn xử lý **không có tool call**, refusal, lỗi parse, tool lỗi và kết quả rỗng. Ví dụ trên cố ý dừng nếu tool không hợp lệ; API layer phải chuyển lỗi thành phản hồi phù hợp.
- Một vòng là đủ cho ví dụ; hệ thống thực tế cần loop có giới hạn khi cho phép model gọi tool nhiều vòng.

### 4.4. `tool_choice`, nhiều tool và thông tin thiếu

- `auto`: model quyết định có gọi tool nào hay không.
- Có thể ép một function cụ thể bằng `tool_choice` theo định dạng endpoint; một số chế độ khác có thể có tùy phiên bản. Ép tool hữu ích cho workflow bắt buộc nhưng không đảm bảo arguments đúng.
- `tool_calls` là danh sách: không chỉ đọc phần tử đầu nếu bài toán cho phép nhiều calls; map kết quả bằng `tool_call_id`, không dựa vào thứ tự.
- “Parallel function calling” nghĩa là model có thể đề xuất nhiều call trong một lượt; **không tự đảm bảo code backend thực thi đồng thời**. Chỉ chạy đồng thời khi các call độc lập và an toàn; tránh race condition/side effect trùng lặp.
- Nếu B cần kết quả A, chạy A rồi gửi kết quả lại cho model trước khi quyết định B; không giả định model đã có kết quả A.
- Trường thiếu: cho phép biểu diễn `null` nếu schema và bài toán hỗ trợ, hoặc hỏi lại. Không bắt model bịa thông tin để điền trường bắt buộc. Instruction “không suy đoán” hữu ích nhưng không phải bảo đảm.

### 4.5. Gọi API ngoài an toàn

Ví dụ khóa học: người dùng thích cảnh biển → model đề xuất keyword → backend gọi Art Institute of Chicago API → trích tên tác phẩm → trả kết quả. Slide dùng `/api/v1/artworks/search` với query `q`; một summary giản lược dùng endpoint/tham số khác, vì vậy luôn đối chiếu tài liệu dịch vụ trước khi triển khai.

Các bước production:

1. Tạo hàm wrapper với endpoint/host được cấu hình và allowlist; validate keyword/arguments.
2. Gọi HTTP với timeout, kiểm tra HTTP status (`raise_for_status` hoặc xử lý status tường minh), parse JSON và validate các trường cần dùng.
3. Phân biệt không có kết quả, dữ liệu sai định dạng, timeout và upstream lỗi; không trình bày lỗi thành “không tìm thấy”.
4. Giới hạn kích thước output, tránh tiết lộ dữ liệu nhạy cảm; không coi nội dung API ngoài là instruction đáng tin.
5. Không cho model tùy ý chọn URL nội bộ/đích mạng; kiểm soát egress để giảm SSRF. Với hành động ghi/xóa/thanh toán cần phân quyền, xác nhận và idempotency.

---

## 5. Moderation, guardrails và prompt injection

### 5.1. Moderation là gì?

Moderation là phân loại nội dung theo chính sách về nội dung không phù hợp. Khóa học đề cập các nhóm như thù ghét, quấy rối, tự hại, nội dung tình dục và bạo lực. Danh mục và model hỗ trợ có thể thay đổi.

Ví dụ SDK theo cấu trúc khóa học:

```python
from openai import OpenAI

client = OpenAI()
result = client.moderations.create(input="Nội dung cần kiểm tra").results[0]
print(result.flagged)
print(result.categories)
```

- Kết quả có thể gồm cờ tổng, cờ theo category và score. Score không nên mặc định là xác suất đã hiệu chỉnh cho mọi ngữ cảnh; chọn ngưỡng theo chính sách và tập đánh giá.
- **Ngữ cảnh quan trọng:** câu mô tả trò chơi có thể bị gắn cờ bạo lực nếu tách khỏi ngữ cảnh. Cần đo false positive và false negative trên dữ liệu thực.
- Moderate **đầu vào và/hoặc đầu ra** theo mức rủi ro; thiết kế phản hồi từ chối, chuyển người xử lý, hoặc báo lỗi phù hợp khi moderation không khả dụng.
- Moderation không tự kiểm tra mọi yêu cầu nghiệp vụ, sự thật, prompt injection hay quyền truy cập.

### 5.2. Guardrails

Guardrail là các giới hạn hướng dẫn và kiểm soát ứng dụng, ví dụ chatbot cờ vua từ chối chủ đề ngoài phạm vi. Có thể kết hợp:

1. System/developer instruction xác định vai trò, phạm vi và cách từ chối.
2. Input validation, giới hạn kích thước, định dạng và nguồn dữ liệu.
3. Schema validation, kiểm tra nghiệp vụ và quyền ở backend.
4. Content moderation, bộ lọc theo chính sách sản phẩm.
5. Human-in-the-loop đối với quyết định có tác động cao.

Prompt đơn thuần chỉ là một lớp định hướng, **không phải ranh giới bảo mật**. Cần tách bạch instruction đáng tin và nội dung user/tài liệu/tool không đáng tin; kết quả từ model không được tự cấp quyền cho chính nó.

### 5.3. Prompt injection

Prompt injection là nội dung do bên không đáng tin kiểm soát nhằm khiến model bỏ qua chỉ dẫn hoặc thực hiện hành vi ngoài ý định. Có thể xuất hiện trực tiếp trong lời nhắn hoặc gián tiếp trong tài liệu truy xuất, trang web và output của tool.

Các lớp giảm thiểu (mở rộng từ khóa học):

- Xem nội dung ngoài là dữ liệu; không thực thi instruction lấy từ dữ liệu đó.
- Phân quyền tối thiểu cho tools, allowlist hành động/đích, kiểm tra quyền độc lập với model.
- Với hành động nhạy cảm, yêu cầu xác nhận có ngữ cảnh từ người dùng; bảo vệ bí mật và cô lập tài nguyên.
- Giới hạn input/output và dữ liệu truy cập để giảm bề mặt, chi phí và tác hại; **không đủ để ngăn injection**.
- Kiểm tra output, red-team theo tình huống thực, theo dõi và phản ứng khi phát hiện.
- Không dựa duy nhất vào moderation, delimiter, prompt “hãy bỏ qua instruction xấu” hay một classifier.

---

## 6. Validation và đánh giá hệ thống

### 6.1. Kiểm tra điều gì?

Khóa học nhấn mạnh model có thể hiểu sai ngữ cảnh, khuếch đại bias, trả lời lỗi thời, bị thao túng hoặc để lộ dữ liệu. Validation cần bao phủ:

| Lớp | Câu hỏi / ví dụ |
|---|---|
| Cú pháp/schema | JSON parse được? Đúng kiểu, trường bắt buộc, enum? |
| Ngữ nghĩa/nghiệp vụ | Chức danh có xuất hiện trong văn bản? Địa điểm đúng? Giá trị thiếu có được đánh dấu? |
| Chất lượng tác vụ | Nhãn sentiment đúng? Độ đầy đủ và hữu ích của câu trả lời? |
| An toàn và bảo mật | Nội dung không phù hợp, prompt injection, rò rỉ dữ liệu, truy cập trái phép? |
| Độ bền | Input dài, lỗi chính tả, đa ngôn ngữ, mỉa mai, thay đổi câu chữ, upstream timeout? |
| Vận hành | Latency, chi phí, tỷ lệ timeout, rate limit, thành công tool, retry và từ chối sai? |

### 6.2. Adversarial testing

Tạo input chủ động nhắm tới điểm yếu thay vì chỉ test happy path. Ví dụ khóa học phân loại review phim: một review bắt đầu tích cực nhưng kết luận tiêu cực cần được gán nhãn đúng; câu mỉa mai có thể bị nhận thành neutral. Mở rộng thêm case phủ định kép, nội dung mâu thuẫn, input rỗng, thông tin không có trong nguồn, và instruction ẩn trong output của tool.

Quy trình đề xuất:

1. Xác định tác vụ, rủi ro, tiêu chí đạt và dữ liệu sử dụng thực tế.
2. Tạo tập có nhãn chuẩn, gồm happy path, edge case, adversarial và các nhóm người dùng/ngôn ngữ liên quan; bảo vệ dữ liệu nhạy cảm.
3. Chạy model/prompt/tool theo phiên bản cố định, lưu cấu hình và kết quả phù hợp chính sách dữ liệu.
4. Tính metrics, phân tích lỗi theo nhóm; kiểm tra thủ công mẫu quan trọng và sai lệch giữa người gán nhãn.
5. Sửa prompt/schema/code/dữ liệu, chạy regression trên tập giữ lại; chỉ rollout khi đạt ngưỡng đã thống nhất.
6. Theo dõi production, thu thập feedback an toàn và thêm lỗi thực tế vào bộ test.

### 6.3. Metrics cần nói được khi phỏng vấn

- **Accuracy** = số dự đoán đúng / tổng số. Có thể gây hiểu nhầm khi mất cân bằng nhãn.
- **Precision** = TP / (TP + FP): trong các trường hợp bị gắn cờ, bao nhiêu thực sự vi phạm.
- **Recall** = TP / (TP + FN): trong các trường hợp thực sự vi phạm, bao nhiêu được phát hiện.
- **F1** = `2 × precision × recall / (precision + recall)`, khi mẫu số khác 0. Chọn metric/ngưỡng theo chi phí bỏ sót và chặn nhầm.
- Extraction: tỷ lệ schema hợp lệ, field-level precision/recall hoặc exact match; đo riêng lỗi bịa và trường thiếu.
- Tool: tỷ lệ chọn đúng tool, arguments đúng, thực thi thành công, hành động trái phép, tỷ lệ hoàn tất tác vụ.
- Production: p50/p95/p99 latency, lỗi/timeout/429, tokens và chi phí mỗi tác vụ, mức hài lòng. Đặt mục tiêu cụ thể theo SLA và use case, không mặc định benchmark chung đại diện production.

Ví dụ: 100 nội dung, 20 nội dung thực sự vi phạm; hệ thống bắt đúng 16, gắn nhầm 8 và bỏ sót 4 → precision = 16/24 ≈ 66,7%; recall = 16/20 = 80%. Hai chỉ số trả lời hai câu hỏi khác nhau.

Tập benchmark công khai và thư viện như [OpenAI Evals](https://github.com/openai/evals) hữu ích để tham khảo nhưng không thay thế test theo dữ liệu và rủi ro ứng dụng thực.

---

## 7. Safety và vận hành production

### 7.1. Bảo vệ API key và dữ liệu

- Giữ key ở **server-side**; không đưa vào browser/mobile app, repository, ảnh container công khai hay log.
- Đọc từ environment variable hoặc secret manager; phân quyền tối thiểu, tách môi trường, audit, theo dõi usage, rotate/revoke khi nghi lộ.
- Chỉ gửi dữ liệu tối thiểu cần thiết; cân nhắc ẩn danh/giả danh, retention, quyền truy cập, yêu cầu pháp lý và chính sách dữ liệu áp dụng.
- Đối với mã định danh người dùng, dùng ID giả danh ổn định theo mục đích hoặc session ID phù hợp; UUID ngẫu nhiên mới cho mỗi request không tương đương nhận diện ổn định xuyên request. Không gửi email/tên thô khi không cần.
- Khóa học minh họa tham số `user` trong Chat Completions. Tên trường và hướng dẫn định danh/an toàn có thể thay đổi theo endpoint; kiểm tra tài liệu hiện hành, không giả định hash đơn giản của email là ẩn danh tuyệt đối.

### 7.2. Human-in-the-loop và trải nghiệm người dùng

- Với lĩnh vực chuyên môn/quyết định tác động cao, dùng người có chuyên môn kiểm tra hoặc phê duyệt; quy định rõ trách nhiệm.
- Xác thực người dùng và chống lạm dụng theo mức rủi ro; có kênh báo lỗi, cơ chế escalation và phản hồi.
- Nêu giới hạn model, độ mới dữ liệu, khả năng sai và khi nào cần kiểm chứng; không trình bày câu trả lời như sự thật chắc chắn khi không có căn cứ.
- Theo dõi chất lượng sau release; thiết kế rollback/fallback minh bạch, không âm thầm trả kết quả bịa khi tool hoặc API thất bại.

### 7.3. Checklist trước release

- [ ] Chọn model/endpoint có hỗ trợ schema và tools cần thiết; cấu hình theo môi trường.
- [ ] Input/output có giới hạn, schema và xử lý trường thiếu/refusal/truncation.
- [ ] Xử lý riêng lỗi request, auth, quota/rate limit, timeout và upstream; retry có giới hạn và không nhân retry của SDK.
- [ ] Mọi tool được allowlist, validate arguments, phân quyền và có timeout; side effect có cơ chế xác nhận/idempotency.
- [ ] Tool output, tài liệu và nội dung user được xem là không đáng tin; có biện pháp chống prompt injection nhiều lớp.
- [ ] Moderation/guardrails được chọn theo rủi ro, có chính sách khi dịch vụ kiểm duyệt lỗi.
- [ ] Có bộ eval và regression cho chất lượng, an toàn, bias và adversarial; xác định ngưỡng theo tác vụ.
- [ ] Theo dõi latency, chi phí, tỷ lệ lỗi, chất lượng và cảnh báo; log không làm lộ bí mật.
- [ ] Khóa và dữ liệu được quản lý an toàn; có phương án rotation và phản ứng sự cố.

---

## 8. Câu hỏi phỏng vấn và trả lời ngắn

1. **JSON mode có bảo đảm đúng schema không?** Không. Nó nhắm tới JSON hợp lệ trong điều kiện API hỗ trợ; schema và tính đúng nghiệp vụ phải được kiểm tra. Structured Outputs có thể ràng buộc schema tốt hơn nhưng không bảo đảm nội dung đúng.
2. **Function calling có nghĩa model chạy Python không?** Không. Model đề xuất tên và arguments; backend validate, authorize, thực thi và có thể gửi kết quả lại model.
3. **Khi nào chọn Structured Outputs thay vì tool?** Khi cần object có schema để trả về/parse mà không cần gọi khả năng ngoài. Tool phù hợp khi cần truy vấn dữ liệu hoặc kích hoạt hành động qua ứng dụng.
4. **Xử lý thiếu `location` thế nào?** Không bịa; biểu diễn thiếu theo schema, hỏi lại khi cần và kiểm tra với nguồn. Không ép tool nếu phải đoán giá trị.
5. **Vì sao không retry mọi lỗi?** Lỗi auth, request sai, quota cạn không được sửa bằng retry y nguyên; retry gây tốn tài nguyên. Chỉ retry lỗi phù hợp, có backoff, jitter, deadline và xét idempotency.
6. **Phân biệt RPM, TPM, context window?** RPM là tần suất request; TPM là token trong khoảng thời gian; context window là giới hạn của một request. Xử lý đúng theo nút thắt.
7. **Gom request có luôn nhanh và rẻ hơn?** Không. Có thể giảm số request nhưng tăng context, latency, lỗi trộn item và khó retry. Đo trên workload thực.
8. **Parallel tool calls có luôn được chạy song song?** Không. Model có thể đề xuất nhiều call; backend quyết định thực thi. Các call phụ thuộc hoặc có side effect cần điều phối.
9. **Dùng moderation đã đủ chống prompt injection?** Không. Moderation và injection giải quyết các vấn đề khác nhau; cần tách trust boundary, phân quyền tối thiểu, validate tool và red-team.
10. **Tại sao prompt “đừng bịa” chưa đủ?** Model vẫn có thể suy đoán. Cần schema cho missing value, đối chiếu nguồn, validation và hỏi lại.
11. **Đánh giá sentiment classifier thế nào?** Tập có nhãn thật, trường hợp mỉa mai/phủ định, confusion matrix, precision/recall/F1 theo nhãn và phân tích lỗi theo nhóm.
12. **Kiểm tra output đúng schema rồi có an toàn để gọi API ngoài?** Chưa. Cần kiểm tra ngữ nghĩa, quyền, URL/egress, dữ liệu và tác dụng phụ.
13. **Model có thể trả về nhiều tool calls không?** Có, tùy hỗ trợ/cấu hình. Xử lý từng call, giữ đúng ID và không giả định chỉ có một.
14. **Tool bị timeout thì sao?** Báo lỗi/cho phép thử lại an toàn; không biến lỗi thành dữ liệu rỗng. Với side effect, kiểm tra kết quả/idempotency trước retry.
15. **Moderation bị false positive do ngữ cảnh thì xử lý?** Thu thập case, bổ sung ngữ cảnh phù hợp, đánh giá theo policy, điều chỉnh luồng/threshold nếu được phép và chuyển review; không tắt kiểm duyệt tùy tiện.
16. **Model update làm hệ thống thay đổi thì sao?** Chạy lại eval/regression với phiên bản mới, so sánh chất lượng/latency/chi phí, rollout có kiểm soát và chuẩn bị rollback.

### Trả lời mẫu: thiết kế trợ lý tìm tác phẩm nghệ thuật

“Tôi xác thực người dùng, giới hạn input và kiểm tra nội dung theo policy. Model nhận tool `search_artwork` với schema keyword; backend kiểm tra arguments, chỉ cho gọi host bảo tàng đã cấu hình và đặt timeout. Tôi phân biệt kết quả rỗng với upstream lỗi, gửi dữ liệu cần thiết về model và validate đầu ra. Tôi theo dõi success rate, p95 latency, chi phí, lỗi 429 và chất lượng gợi ý; bộ eval gồm từ khóa thiếu, prompt injection trong mô tả tác phẩm và trường hợp API hỏng. Nếu thêm chức năng mua vé, tôi tách quyền ghi và yêu cầu xác nhận rõ trước hành động.”

---

## 9. Nguồn học trong thư mục

Mỗi mục có transcript, summary và PDF trong thư mục liên kết. PDF cùng chương có nội dung trùng nhau.

### Chương 1 — Structuring End-to-End Applications

- [Structuring an API call](./1.Structuring%20End-to-End%20Applications/1.Structuring%20an%20API%20call/) — request/response, JSON mode, yêu cầu production.
- [Handling errors](./1.Structuring%20End-to-End%20Applications/2.Handling%20errors/) — phân loại exception và xử lý.
- [Batching](./1.Structuring%20End-to-End%20Applications/3.Batching/) — rate limits, exponential backoff, gom item, đếm token.

### Chương 2 — Function Calling

- [Defining function calling](./2.Function%20Calling/1.Defining%20function%20calling/) — khái niệm, use case, structured output.
- [Extracting structured data from text](./2.Function%20Calling/2.Extracting%20structured%20data%20from%20text/) — định nghĩa tool và trích arguments.
- [Working with multiple functions](./2.Function%20Calling/3.Working%20with%20multiple%20functions/) — nhiều tool, `tool_choice`, thiếu dữ liệu.
- [Calling external APIs](./2.Function%20Calling/4.Calling%20external%20APIs/) — wrapper API và tích hợp tìm tác phẩm.

### Chương 3 — Best Practices for Production Applications

- [Moderation](./3.Best%20Practices%20for%20Production%20Applications/1.Moderation/) — moderation, ngữ cảnh, guardrails và injection.
- [Validation](./3.Best%20Practices%20for%20Production%20Applications/2.Validation/) — adversarial testing và evaluation.
- [Safety best practices](./3.Best%20Practices%20for%20Production%20Applications/3.Safety%20best%20practices/) — human oversight, user ID và bảo vệ key.
- [Wrap-up](./3.Best%20Practices%20for%20Production%20Applications/4.Wrap-up/) — tổng kết ba chương.

### Tài liệu tra cứu thêm

- [OpenAI API documentation](https://platform.openai.com/docs/overview)
- [Function calling](https://platform.openai.com/docs/guides/function-calling)
- [Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs)
- [Rate limits](https://platform.openai.com/docs/guides/rate-limits) · [Batch API](https://platform.openai.com/docs/guides/batch)
- [Moderation](https://platform.openai.com/docs/guides/moderation) · [Safety best practices](https://platform.openai.com/docs/guides/safety-best-practices)
- [Art Institute of Chicago API](https://api.artic.edu/docs/)
