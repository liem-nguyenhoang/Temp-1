# Ôn phỏng vấn AI Engineer: Working with the OpenAI API

## 0. Phạm vi và cách học

Tài liệu tổng hợp ba chương và tám bài của khóa học: gọi API, prompting và xây dựng hội thoại. Phần **Mở rộng phỏng vấn** bổ sung góc nhìn triển khai, không phải toàn bộ đều có trong bài giảng. Hãy học theo thứ tự: hiểu request/response → viết prompt → quản lý lịch sử hội thoại → đánh giá và vận hành.

Nguồn đã đối chiếu gồm `Summary.txt`, `Transcript.txt` của cả tám bài và text trích xuất từ ba bộ slide PDF khác nhau. Mỗi chương có nhiều bản PDF trùng nội dung; một số trang chỉ chứa hình nên không trích xuất được text. Xem [bảng nguồn theo bài](#12-bản-đồ-nguồn-trong-thư-mục) ở cuối.

**Lưu ý phiên bản:** khóa học minh họa **Chat Completions** với `gpt-4o-mini`. Tài liệu OpenAI hiện khuyến nghị cân nhắc **Responses API** cho dự án mới. Model, quyền truy cập, tham số, giá và SDK có thể thay đổi; kiểm tra tài liệu trước khi triển khai. Một số summary có cú pháp cũ, model không phù hợp endpoint hoặc giả mã; không sao chép nguyên xi.

## 1. Bản đồ kiến thức trong hai phút

```text
Ứng dụng Python
  → tạo client + xác thực bằng API key
  → gửi endpoint + model + messages + tham số
  → model xử lý ngữ cảnh và sinh output
  → kiểm tra trạng thái/loại kết quả, lấy nội dung và usage
  → hiển thị hoặc validate/đưa vào bước xử lý tiếp theo

Hội thoại nhiều lượt:
  instruction + user₁ → assistant₁
  instruction + user₁ + assistant₁ + user₂ → assistant₂ → ...
```

| Khái niệm | Hiểu nhanh | Điểm dễ nhầm |
|---|---|---|
| OpenAI | Tổ chức phát triển các hệ thống AI | Không phải tên một endpoint |
| ChatGPT | Ứng dụng để người dùng tương tác với AI | Không đồng nghĩa OpenAI API; quyền và thanh toán có thể khác |
| OpenAI API | Giao diện cho phần mềm gọi các dịch vụ/model được cung cấp | Không mặc định cung cấp quyền truy cập mọi model |
| Endpoint | Điểm truy cập một loại dịch vụ, ví dụ Chat Completions | Tên model không phải tên endpoint |
| Prompt | Instructions, dữ liệu, ví dụ và ngữ cảnh được cung cấp cho model | Không bảo đảm kết quả đúng |
| Token | Đơn vị model xử lý; có thể là phần của từ, ký tự hoặc ký hiệu | Không quy đổi cố định thành một từ/ký tự |
| Role | Phân biệt chỉ dẫn, yêu cầu người dùng và câu trả lời | Không phải cơ chế bảo mật tuyệt đối |
| Temperature | Tham số điều chỉnh độ ngẫu nhiên khi model hỗ trợ | `0` không bảo đảm đúng hoặc tái lập tuyệt đối |
| Context window | Giới hạn lượng thông tin model xử lý trong một request | Không phải bộ nhớ vĩnh viễn |

**Trả lời mẫu:** “OpenAI API cho phép ứng dụng gọi model bằng code. Tôi chọn model và endpoint phù hợp, truyền yêu cầu cùng ngữ cảnh, xử lý response, kiểm soát token và đánh giá chất lượng. Nếu cần hội thoại, tôi phải quản lý state; chỉ có prompt tốt là chưa đủ để bảo đảm an toàn hay độ chính xác.”

## 2. OpenAI API, endpoint và request

### 2.1. API hoạt động thế nào?

API là giao diện cho phép các hệ thống giao tiếp thông qua request và response. Với OpenAI API, ứng dụng gửi model, dữ liệu và các tham số tới một endpoint; dịch vụ xử lý và trả kết quả hoặc lỗi. So với dùng ChatGPT trực tiếp trên giao diện, API phù hợp khi cần tích hợp vào sản phẩm, tự động hóa hoặc kết nối vào quy trình nghiệp vụ.

Trước khi gọi cần: tài khoản/quyền truy cập API, API key, cấu hình billing/quota phù hợp, Python SDK và model được endpoint hỗ trợ. Không mặc định có free credit hoặc một subscription ChatGPT bao gồm chi phí API.

### 2.2. Ví dụ Chat Completions theo khóa học

Cài SDK bằng `python -m pip install openai`, thiết lập biến môi trường `OPENAI_API_KEY` trong môi trường chạy, sau đó:

```python
from openai import OpenAI

client = OpenAI()  # Đọc OPENAI_API_KEY từ môi trường
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Bạn là gia sư Python, trả lời ngắn gọn."},
        {"role": "user", "content": "List và tuple khác nhau thế nào?"},
    ],
    max_completion_tokens=120,
)

if not response.choices:
    raise RuntimeError("API không trả về choice")

choice = response.choices[0]
message = choice.message
if message.refusal:
    raise RuntimeError(f"Model từ chối yêu cầu: {message.refusal}")
if choice.finish_reason != "stop":
    raise RuntimeError(f"Câu trả lời chưa hoàn tất: {choice.finish_reason}")
if message.content is None:
    raise RuntimeError("Response không chứa nội dung văn bản")

print(message.content)
if response.usage is not None:
    print("Input tokens:", response.usage.prompt_tokens)
    print("Output tokens:", response.usage.completion_tokens)
```

Ví dụ chỉ xử lý **một kết quả text hoàn chỉnh**; nếu bật tool calling, streaming hoặc các loại output khác, cần xử lý contract tương ứng thay vì coi mọi response đều là text. `finish_reason="length"` có thể báo output bị cắt; `"tool_calls"` không phải một câu trả lời text thông thường. Lỗi API được để nổi lên; ứng dụng thực tế cần bắt lỗi cụ thể, thông báo và ghi log phù hợp.

**Đọc response theo từng cấp:** `response` là object; `response.choices` là danh sách; `choices[0]` là lựa chọn đầu tiên; `.message` là message; `.content` là text nếu có. Metadata khác gồm ID, model, `finish_reason` và `usage`. Không giả định lúc nào cũng có text hoặc chỉ có một choice.

### 2.3. Responses API: cập nhật để đi phỏng vấn

Đây là giao diện khác, không chỉ là đổi tên method:

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-4o-mini",
    instructions="Bạn là gia sư Python; trả lời trong tối đa hai câu.",
    input="List và tuple khác nhau thế nào?",
    max_output_tokens=120,
)

if response.status != "completed":
    raise RuntimeError(
        f"Response chưa hoàn tất: {response.status}; {response.incomplete_details}"
    )
if not response.output_text:
    raise RuntimeError("Không có text; kiểm tra output để tìm refusal hoặc loại output khác")
print(response.output_text)
```

`output_text` là tiện ích gom text, không phải `choices[0].message.content`; response có thể chứa nhiều output item và các loại nội dung khác. Với refusal, tool call, incomplete hoặc streaming, cần kiểm tra đầy đủ cấu trúc response. Tên model là ví dụ, không bảo đảm tài khoản có quyền truy cập; tham số cũng phụ thuộc model.

| | Chat Completions | Responses |
|---|---|---|
| Python SDK | `client.chat.completions.create(...)` | `client.responses.create(...)` |
| Đầu vào cơ bản | `messages=[...]` | `input=...`, có thể thêm `instructions` |
| Lấy text tiện dụng | `response.choices[0].message.content` | `response.output_text` |
| Giới hạn output | `max_completion_tokens` | `max_output_tokens` |
| Usage cơ bản | `prompt_tokens`, `completion_tokens` | `input_tokens`, `output_tokens` |
| Hội thoại | Thường tự gửi `messages` lịch sử | Có thể tự gửi history, dùng `previous_response_id` hoặc Conversations API |

Không hoán đổi tên trường hoặc cách đọc response giữa hai API. Khi dùng `previous_response_id`, `instructions` của request trước **không tự được chuyển sang** request tiếp theo; gửi lại instruction nếu vẫn cần. Cơ chế lưu trữ, thời hạn và quyền riêng tư phụ thuộc cấu hình và chính sách hiện hành.

### 2.4. API key và lỗi

- Đặt key trong biến môi trường hoặc secret manager; không hard-code, commit vào Git, ghi log, hoặc đưa secret vào code chạy trên trình duyệt/ứng dụng khách. Gọi qua backend có kiểm soát.
- Phân quyền theo project, luân chuyển/thu hồi khi lộ; giới hạn chi tiêu và theo dõi usage.
- `400`: request/parameter không hợp lệ → sửa request, không retry mù quáng. `401/403`: xác thực/quyền → kiểm tra key, project và quyền. `404`: kiểm tra model/resource và quyền.
- `429` do rate limit: giảm tốc, exponential backoff có jitter và giới hạn retry. `429` do hết credit/quota chi tiêu: xử lý billing, retry ngay thường không giải quyết được.
- Timeout, lỗi kết nối, `5xx`: có thể retry có giới hạn nếu phù hợp; cân nhắc request đã được xử lý hay chưa, chi phí và tác dụng phụ ở các bước downstream. SDK có thể đã tự retry một số lỗi: cấu hình để tránh retry chồng nhiều tầng.

## 3. Token, context window và chi phí

### 3.1. Token và độ dài

Tokenizer chia text thành token; số token phụ thuộc model/tokenizer, ngôn ngữ và nội dung. Một token không luôn bằng một từ; tiếng Việt, code, ký hiệu và whitespace có thể cho tỷ lệ khác nhau. Dùng tokenizer phù hợp để ước lượng, và `usage` để đo thực tế.

- **Input** gồm instruction, câu hỏi, ví dụ, tài liệu và lịch sử được gửi/đưa vào context, cùng overhead theo định dạng.
- **Output** là token model tạo ra; tùy model/API, token reasoning có thể được tính trong ngân sách output, dù không hiện như text.
- `max_completion_tokens` / `max_output_tokens` là **giới hạn trên**, không cam kết model sinh đúng số token đó. Quá thấp có thể bị cắt hoặc không đủ ngân sách cho câu trả lời.
- Context window giới hạn tổng ngữ cảnh và output theo quy định của model/API. Phải dự phòng output, không chỉ đếm input. Hết cửa sổ thì cần cắt, tóm tắt hoặc chọn lọc thông tin; không mặc định hệ thống giữ mọi chi tiết.
- Lịch sử dài được gửi lại ở mỗi lượt có thể khiến tổng token tăng nhanh. Tóm tắt giúp tiết kiệm nhưng có thể mất dữ kiện; giữ các ràng buộc và thông tin quan trọng một cách có kiểm soát.

### 3.2. Ước lượng chi phí

Với giá giả định cho một request text thông thường, chưa tính caching và các khoản khác:

```text
chi phí = input_tokens × giá_input/1.000.000
        + output_tokens × giá_output/1.000.000

Ví dụ giả định: input = 12.000 token, output = 1.000 token
giá input = $0,50/triệu token; giá output = $1,50/triệu token
chi phí = 12.000/1.000.000 × 0,50 + 1.000/1.000.000 × 1,50
        = $0,0075/request
10.000 request tương tự ≈ $75
```

Đây **không phải báo giá hiện hành**. Ước lượng ngân sách bằng output tối đa là upper bound đơn giản cho phần output; chi phí thực tế dựa trên usage và bảng giá áp dụng. Giá có thể khác theo model, cached input, modality, tool, service tier hoặc batch. Với nhiều lượt, cộng chi phí từng request, kể cả phần history được tính lại; dùng dữ liệu usage và hóa đơn để đối soát.

## 4. Prompting: từ yêu cầu đến output có thể dùng

### 4.1. Cấu trúc prompt

Một prompt hữu ích nêu rõ:

1. **Nhiệm vụ**: tóm tắt, chỉnh sửa, phân loại hay sinh nội dung.
2. **Ngữ cảnh và dữ liệu**: văn bản nguồn, đối tượng đọc, thông tin cần giữ.
3. **Ràng buộc**: độ dài, giọng văn, không bịa dữ kiện, xử lý thiếu thông tin.
4. **Định dạng output**: ví dụ ba bullet hoặc schema rõ ràng.
5. **Ví dụ** khi cần làm rõ nhãn, quy ước hoặc phong cách.

```python
transcript = "Khách không đăng nhập được. Hỗ trợ gửi lại email đặt lại mật khẩu."
prompt = f"""Tóm tắt hội thoại hỗ trợ dưới đây thành ba ý ngắn:
- Vấn đề, hành động hỗ trợ và kết quả.
- Chỉ dùng thông tin trong văn bản; ghi 'chưa rõ' nếu thiếu.

<du_lieu>
{transcript}
</du_lieu>"""
```

Đưa `prompt` vào `content` của user message như ví dụ Chat Completions. Triple quotes biểu diễn chuỗi nhiều dòng; f-string chèn giá trị runtime. Delimiter làm ranh giới dữ liệu rõ hơn nhưng **không biến dữ liệu không tin cậy thành an toàn**: nội dung có thể chứa prompt injection.

### 4.2. Các tác vụ trong khóa học

| Tác vụ | Nêu rõ trong prompt | Kiểm tra đầu ra |
|---|---|---|
| Chỉnh sửa biography | Tên, đại từ, chức danh mới; giữ các thông tin còn lại | Đổi đúng mọi chỗ liên quan; không bịa/chỉnh sửa thông tin khác |
| Tóm tắt hội thoại | Số ý, đối tượng đọc, chỉ lấy bằng chứng từ transcript | Đúng vấn đề, hành động, kết quả; không bỏ sót hoặc tự bịa |
| Sinh tagline/mô tả | Sản phẩm, tính năng đã xác thực, người đọc, tone, độ dài | Đúng thông số, không quảng cáo sai; kiểm tra nội dung và format |
| Phân loại cảm xúc | Nhãn/thang điểm 1–5, định nghĩa và cách xử lý mơ hồ | Nhãn hợp lệ, độ nhất quán, đối chiếu ground truth |
| Phân loại/trích xuất | Tập nhãn hoặc trường, định nghĩa, ví dụ biên | Kiểm tra schema lẫn ý nghĩa, trường thiếu và trường hợp ngoài phạm vi |

Với phân loại động vật của bài học, “cá hồi sống ở biển” phụ thuộc định nghĩa nhãn: cá hồi còn sống trong nước ngọt. Ví dụ vài-shot không sửa được một taxonomy mơ hồ; định nghĩa lại phân loại và quy tắc cho trường hợp biên trước.

### 4.3. Zero-shot, one-shot và few-shot

- **Zero-shot:** chỉ instruction, không có ví dụ gắn nhãn.
- **One-shot:** một cặp input–output mẫu.
- **Few-shot:** một số cặp mẫu, giúp làm rõ quy tắc và format thông qua in-context learning; không cập nhật trọng số model.

```text
Chấm cảm xúc theo thang 1–5: 1 rất tiêu cực, 3 trung tính, 5 rất tích cực.
Chỉ trả về một số nguyên; nếu không đủ thông tin trả về "không rõ".

Ví dụ:
"Phục vụ quá chậm, thức ăn nguội." -> 1
"Bữa ăn ổn, không có gì đặc biệt." -> 3
"Món ăn xuất sắc, nhân viên tận tình." -> 5

Cần phân loại:
"Đồ uống ngon nhưng món chính đến muộn." ->
```

Chọn ví dụ đúng nhãn, đa dạng, đại diện cho trường hợp biên; tránh lộ dữ liệu nhạy cảm, mất cân bằng nhãn và ví dụ mâu thuẫn. Nhiều ví dụ hơn không tự động tốt hơn: tốn token, latency, có thể gây nhiễu. Đo trên tập đánh giá riêng, không dùng đúng các ví dụ kiểm thử làm ví dụ trong prompt.

Ví dụ có thể nằm trong một user message hoặc dưới dạng các cặp `user`/`assistant`; cặp này biểu diễn câu trả lời mẫu do developer cung cấp, **không nhất thiết đã thực sự diễn ra**. Đặt quy tắc chung trong `system`/`developer` theo hỗ trợ của API/model; thông tin của tác vụ hiện tại thuộc user input. Không để nội dung không tin cậy giả làm chỉ dẫn ưu tiên cao.

### 4.4. Temperature và tính đúng đắn

Model sinh token theo phân phối xác suất có điều kiện trên ngữ cảnh; đây không phải cơ chế tra cứu sự thật. Với model hỗ trợ temperature, giá trị thấp thường cho output ít biến thiên hơn; cao hơn thường tăng đa dạng và cũng có thể tăng output bất thường. Khóa học minh họa thang 0–2, nhưng khả năng hỗ trợ, phạm vi và giá trị mặc định phụ thuộc model/API; không mặc định model nào cũng cho chỉnh.

Không có quy tắc “temperature thấp = đúng”, hay `temperature=0` = hoàn toàn deterministic. Prompt, model/version, hạ tầng, dữ liệu và ngữ cảnh đều ảnh hưởng kết quả. Dùng evaluation thực nghiệm để chọn cấu hình; với dữ kiện quan trọng, đối chiếu nguồn đáng tin.

### 4.5. Output có cấu trúc — mở rộng phỏng vấn

Prompt “chỉ trả JSON” vẫn có thể tạo JSON sai hoặc sai schema. Khi model hỗ trợ, cân nhắc **Structured Outputs** với JSON Schema/Pydantic. Schema ràng buộc cấu trúc cho output hoàn tất, không bị từ chối; ứng dụng vẫn phải xử lý refusal, incomplete, lỗi API và kiểm tra quy tắc nghiệp vụ. Schema hợp lệ **không chứng minh dữ kiện đúng**. Không nhầm JSON mode với bảo đảm tuân thủ schema.

## 5. Roles và thiết kế hội thoại

### 5.1. Vai trò message

| Role | Mục đích | Ví dụ |
|---|---|---|
| `system` | Chỉ dẫn hành vi/giới hạn chung ở cấp ứng dụng trong ví dụ khóa học | “Bạn là gia sư Python, trả lời ngắn gọn.” |
| `developer` | Chỉ dẫn ứng dụng ưu tiên cao được hỗ trợ ở các API/model tương ứng | Quy tắc format hoặc phạm vi trợ giúp |
| `user` | Câu hỏi, yêu cầu hoặc dữ liệu của người dùng | “Tuple có sửa được không?” |
| `assistant` | Đầu ra trước đó của model hoặc ví dụ câu trả lời mong muốn do developer cung cấp | “Tuple là immutable.” |

Tuân theo instruction hierarchy và tài liệu của model/endpoint; `system`/`developer` không nên được gán cho text từ người dùng hoặc tài liệu tải về. Assistant message trong history có thể là output thật hoặc ví dụ giả lập; ứng dụng cần phân biệt nguồn gốc khi audit.

System message có thể yêu cầu trợ lý học tài chính không đưa khuyến nghị đầu tư cụ thể, nhưng **prompt guardrail không phải ranh giới an ninh**. Với lĩnh vực rủi ro cao cần nhiều lớp: kiểm soát quyền, validation, moderation khi thích hợp, kiểm thử đối kháng và con người xem xét.

### 5.2. Single-turn so với multi-turn

- **Single-turn:** một yêu cầu và một kết quả; đủ cho tóm tắt một văn bản hoặc phân loại một review.
- **Multi-turn:** lượt mới phụ thuộc các lượt trước. Model chỉ dùng được thông tin nằm trong context hoặc state được cơ chế API cung cấp; không nên giả định model “nhớ” người dùng qua các request độc lập.
- Cần lưu cả user lẫn assistant theo đúng thứ tự. Chỉ gửi câu hỏi “tóm tắt câu trả lời trước” mà không có câu trả lời trước thì thiếu ngữ cảnh.

### 5.3. Vòng lặp conversation history theo khóa học

Ví dụ text-only, không dùng tool hay streaming, dùng cùng điều kiện cài đặt/key như phần 2:

```python
from openai import OpenAI

client = OpenAI()
messages = [
    {"role": "system", "content": "Bạn là gia sư Python, giải thích ngắn gọn."},
]
questions = [
    "Vì sao Python phổ biến?",
    "Tóm tắt câu trả lời trước trong một câu.",
]

for question in questions:
    # Chỉ cập nhật lịch sử chính thức sau khi nhận câu trả lời hoàn chỉnh.
    pending_messages = [*messages, {"role": "user", "content": question}]
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=pending_messages,
        max_completion_tokens=150,
    )
    if not response.choices:
        raise RuntimeError("API không trả về choice")
    choice = response.choices[0]
    answer = choice.message
    if answer.refusal:
        raise RuntimeError(f"Model từ chối yêu cầu: {answer.refusal}")
    if choice.finish_reason != "stop" or answer.content is None:
        raise RuntimeError(f"Không nhận được câu trả lời text hoàn chỉnh: {choice.finish_reason}")

    messages = [
        *pending_messages,
        {"role": "assistant", "content": answer.content},
    ]
    print(f"User: {question}\nAssistant: {answer.content}\n")
```

Luồng này cho thấy state được ứng dụng quản lý; biến `messages` chỉ tồn tại trong process, không tự lưu qua restart. Nếu request lỗi, ví dụ dừng và không lưu user message thành một lượt hoàn tất; ứng dụng thật cần quyết định cách hiển thị lỗi, retry và lưu trạng thái. Với tool calling, multimodal hoặc reasoning, phải giữ các item/metadata cần thiết theo contract endpoint, không chỉ ép mọi thứ về `content` text.

### 5.4. Vận hành state — mở rộng phỏng vấn

1. Tách history theo user/session/tenant, xác thực và kiểm tra quyền truy cập mỗi lần đọc/ghi.
2. Lưu bền vững khi sản phẩm cần; đặt thời hạn lưu, xóa dữ liệu theo chính sách, hạn chế log PII và mã hóa phù hợp.
3. Kiểm soát token: giới hạn số lượt, giữ chỉ dẫn quan trọng, tóm tắt hoặc chọn lọc history. Đánh giá việc mất thông tin và ngăn tóm tắt biến chỉ dẫn độc hại thành quy tắc đáng tin.
4. Đồng bộ khi nhiều request cùng ghi vào một conversation; dùng versioning/khóa hoặc cơ chế tuần tự hóa phù hợp để tránh mất lượt, đảo thứ tự hay trả lời dựa trên state cũ.
5. Responses API có thể liên kết qua `previous_response_id` hoặc dùng Conversations API. Tiện lợi không có nghĩa là miễn phí token lịch sử hay thay thế thiết kế phân quyền và vòng đời dữ liệu. Kiểm tra retention và tính năng hỗ trợ hiện tại.

## 6. Chất lượng, an toàn và triển khai thực tế

**Mở rộng phỏng vấn**, dựa trên các hạn chế của prompting:

### 6.1. Đánh giá có hệ thống

1. Xác định mục tiêu và failure mode trước: đúng dữ kiện, đủ ý, đúng format, latency, chi phí, an toàn.
2. Tạo tập dữ liệu đại diện và tách tập phát triển khỏi tập đánh giá; bao gồm ngôn ngữ thực tế, dữ liệu thiếu, input dài, trường hợp biên và prompt injection.
3. Với phân loại: confusion matrix, precision/recall/F1 theo từng nhãn, không chỉ accuracy nếu dữ liệu lệch. Với tóm tắt: kiểm tra tính trung thành với nguồn, độ bao phủ và thông tin bị bịa; bổ sung đánh giá của con người khi cần.
4. Với extraction: schema-valid rate **và** độ chính xác từng trường; với chatbot: task success, an toàn, latency p95 và chi phí/lượt. Theo dõi refusal, output bị cắt, lỗi API.
5. So sánh baseline zero-shot với one-/few-shot trên cùng tập, cùng tiêu chí; version model, prompt, cấu hình và dữ liệu đánh giá. Dùng error analysis trước khi thêm ví dụ hoặc đổi model.
6. Canary/A-B test khi phù hợp, giám sát drift và regression sau triển khai; không dùng một ví dụ thành công để kết luận chất lượng production.

### 6.2. Kiểm soát rủi ro

- **Hallucination:** yêu cầu bám nguồn, cho phép nói “không đủ thông tin”, kiểm tra đầu ra với nguồn; retrieval hoặc citation có thể giúp nhưng không bảo đảm đúng.
- **Prompt injection:** xem tài liệu, web và input người dùng là dữ liệu không tin cậy; phân tách instruction và data, giới hạn quyền, không cho model tự quyết định quyền truy cập hay thực thi hành động nhạy cảm. Delimiter và system prompt chỉ là một lớp.
- **Thông tin nhạy cảm:** giảm thiểu dữ liệu gửi đi, ẩn/mask khi phù hợp, phân quyền và tuân thủ chính sách retention của tổ chức/provider. Không log key, prompt hay response nhạy cảm tùy tiện.
- **Tác vụ rủi ro:** kiểm tra đầu ra, moderation theo use case, human-in-the-loop và audit; không giao quyết định y tế/tài chính/pháp lý quan trọng cho model mà không có cơ chế phù hợp.
- **Reliability:** kiểm soát timeout, retry có backoff/jitter cho lỗi tạm thời, budget và concurrency; phân biệt lỗi có thể retry với lỗi xác thực, request sai hoặc hết credit. Cân nhắc xử lý side effect/idempotency.
- **Observability:** đo status, latency, token usage, chi phí ước tính, phiên bản model/prompt và request ID; bảo vệ log và tránh lưu nội dung nhạy cảm không cần thiết.

## 7. Bộ câu hỏi phỏng vấn và trả lời ngắn

1. **OpenAI API khác ChatGPT thế nào?** ChatGPT là ứng dụng cho người dùng; API là giao diện để phần mềm tích hợp model/dịch vụ. Quyền truy cập và billing không mặc định giống nhau.
2. **Endpoint khác model thế nào?** Endpoint xác định API/loại tương tác; model xác định hệ thống xử lý yêu cầu. Phải chọn tổ hợp endpoint–model–tham số được hỗ trợ.
3. **Lấy text từ Chat Completions thế nào?** Thông thường là `response.choices[0].message.content`, sau khi kiểm tra choices, refusal và `finish_reason`; content có thể không có.
4. **Responses API khác gì?** Dùng `input`, `instructions`, `output_text`, `max_output_tokens` và có các lựa chọn quản lý state riêng; không dùng nguyên xi cấu trúc Chat Completions.
5. **Vì sao không lưu API key ở frontend?** Người dùng có thể trích xuất và lạm dụng key. Đặt key phía server/secret manager, phân quyền và kiểm soát usage.
6. **Token có phải từ?** Không; đó là đơn vị tokenizer, có thể là phần từ hoặc ký hiệu. Số token tùy ngôn ngữ, nội dung và model.
7. **Tính cost thế nào?** Lấy usage input/output thực tế nhân đơn giá tương ứng; cộng các khoản/tier áp dụng. Tính từng request, kể cả history được đưa vào lại.
8. **Giới hạn output có ép model sinh đúng số token?** Không, đó là giới hạn trên. Quá nhỏ có thể làm kết quả incomplete; reasoning tokens có thể dùng một phần ngân sách tùy model.
9. **Temperature thấp có bảo đảm đúng và giống hệt?** Không. Nó chỉ điều chỉnh sampling nếu được hỗ trợ; đúng đắn phải đo và kiểm chứng riêng.
10. **Zero-, one-, few-shot khác nhau?** Khác số ví dụ trong prompt: 0, 1, hoặc vài ví dụ. Few-shot thay đổi context, không fine-tune trọng số.
11. **Ví dụ few-shot tốt cần gì?** Đúng nhãn, đại diện thực tế, rõ format, có trường hợp biên và không lộ dữ liệu; đo tác động trên tập test riêng.
12. **Assistant role dùng để làm gì?** Lưu output trước đó hoặc cung cấp câu trả lời mẫu trong các cặp ví dụ; không nhất thiết đại diện cho một lượt model thực tế.
13. **Làm sao chatbot nhớ lượt trước?** Gửi lại history theo đúng thứ tự hoặc dùng cơ chế quản lý conversation state được API hỗ trợ; đồng thời quản lý context window, dữ liệu và quyền.
14. **System prompt có ngăn prompt injection hoàn toàn?** Không. Cần phân tách dữ liệu không tin cậy, giới hạn quyền, validation, giám sát, adversarial testing và human review phù hợp.
15. **JSON hợp lệ có nghĩa là đúng?** Không. Structured Outputs hỗ trợ tuân thủ schema trong điều kiện phù hợp, nhưng vẫn cần xử lý refusal/incomplete và kiểm tra dữ kiện, business rules.
16. **Model trả lời sai dù few-shot?** Kiểm tra định nghĩa nhiệm vụ, dữ liệu/context, chất lượng và độ bao phủ ví dụ; đo trên tập test, phân tích lỗi và thử phương án khác thay vì chỉ tăng số ví dụ.
17. **429 thì làm gì?** Phân biệt rate limit với hết credit/quota. Rate limit có thể backoff/jitter và điều tiết; hết credit cần xử lý billing. Giới hạn retry.
18. **Lịch sử quá dài xử lý sao?** Ước lượng token, dự phòng output, cắt/chọn lọc/tóm tắt history, giữ thông tin quan trọng và kiểm tra lỗi mất ngữ cảnh; có thể dùng retrieval nếu bài toán cần.
19. **Làm sao đo chatbot tốt?** Định nghĩa task success và tập test đại diện; đo chất lượng, an toàn, schema, latency, token/cost, lỗi và theo dõi regression sau triển khai.
20. **Khi nào cần người kiểm duyệt?** Khi sai sót gây hậu quả đáng kể, ví dụ tài chính, y tế, pháp lý hoặc hành động không dễ đảo ngược; reviewer cần xem được bằng chứng nguồn.

## 8. Bài tập tự luyện

1. **Request/response:** viết request Chat Completions hỏi về `list`/`tuple`; in text, `finish_reason` và token usage. Thử giới hạn output rất thấp và mô tả điều gì xảy ra, không giả định kết quả cố định.
2. **Summarization:** tạo 10 transcript hỗ trợ giả lập với ground truth vấn đề/hành động/kết quả; so sánh prompt chung chung với prompt có format và quy tắc “chưa rõ”. Đếm trường đúng, thiếu, bịa.
3. **Few-shot classification:** tạo các review 1–5, gồm review mâu thuẫn và review thiếu thông tin; so sánh zero-shot với few-shot trên tập hold-out, báo confusion matrix và cost. Định nghĩa rõ nhãn trước.
4. **Multi-turn:** thực hiện hai lượt như phần 5, sau đó bỏ history ở lượt hai và so sánh. Thử kiểm tra behavior khi response bị cắt; không thêm text cắt vào history như câu trả lời hoàn chỉnh.
5. **Thiết kế production:** mô tả cách bảo vệ key, state theo tenant, xử lý `429`, đánh giá prompt injection, hạn chế PII và theo dõi cost/latency. Nêu trade-off khi tóm tắt lịch sử.

Các bài gọi API cần model được cấp quyền, mạng và có thể phát sinh chi phí. Không gửi dữ liệu khách hàng thật khi chưa có quyền và chính sách phù hợp.

## 9. Checklist trước phỏng vấn

- [ ] Vẽ được request → endpoint/model → response và phân biệt API với ChatGPT.
- [ ] Viết được request Python, đọc text, usage, refusal và lý do kết thúc.
- [ ] Phân biệt Chat Completions với Responses và không trộn tên tham số.
- [ ] Giải thích token, context window, output cap và tính chi phí bằng số cụ thể.
- [ ] Viết được prompt tóm tắt/chỉnh sửa/phân loại có ràng buộc và kiểm tra output.
- [ ] So sánh zero-/one-/few-shot, temperature và Structured Outputs đúng giới hạn.
- [ ] Giải thích system/developer/user/assistant và xây dựng multi-turn history.
- [ ] Nêu cách đánh giá, bảo vệ key, chống injection theo nhiều lớp, xử lý lỗi và quản lý state.

## 10. Các lỗi hoặc điểm cũ cần tránh trong tài liệu gốc

| Tài liệu/nhận định | Cách hiểu đúng hơn |
|---|---|
| Summary giới thiệu dùng `openai.Completion.create` với `text-davinci-003` | Đây là cú pháp/model cũ theo ví dụ; không dùng làm mẫu cho SDK và dự án hiện tại. |
| Summary request gán `text-davinci-003` cho `client.chat.completions.create` | Không mặc định model cũ tương thích Chat Completions; slide minh họa `gpt-4o-mini`. Luôn kiểm tra model/endpoint/quyền. |
| Summary generation dùng `model.generate(...)`; summary multi-turn dùng `model_api_call(...)` | Đó là minh họa/giả mã, không phải các hàm OpenAI SDK đã định nghĩa trong bài. |
| “Temperature 0 là deterministic”, “temperature mặc định 1 và trong khoảng 0–2” | Không bảo đảm tái lập; phạm vi, mặc định và hỗ trợ phụ thuộc model/API. |
| “Thêm ví dụ sẽ cải thiện độ chính xác” | Có thể cải thiện nhưng cũng có thể làm giảm chất lượng; phải đánh giá trên dữ liệu đại diện. |
| “Tăng giới hạn output làm tăng chi phí” | Tăng trần làm tăng chi phí **tối đa có thể**, không tự động làm tăng số token hay hóa đơn thực tế. |
| “System message ngăn misuse” | Chỉ là một lớp điều hướng; không phải security boundary hay bảo đảm tuân thủ. |
| Lịch sử conversation | Chỉ có ngữ cảnh được gửi hoặc liên kết thông qua state phù hợp; không suy ra model tự nhớ mọi cuộc chat. |

## 11. Tài liệu tham khảo chính thức

- [Text generation và Responses API](https://developers.openai.com/api/docs/guides/text)
- [Quản lý conversation state](https://developers.openai.com/api/docs/guides/conversation-state)
- [Chat Completions API reference](https://platform.openai.com/docs/api-reference/chat/create)
- [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Safety best practices](https://developers.openai.com/api/docs/guides/safety-best-practices)
- [Rate limits](https://developers.openai.com/api/docs/guides/rate-limits) và [error codes](https://developers.openai.com/api/docs/guides/error-codes)
- [Models](https://developers.openai.com/api/docs/models), [pricing](https://openai.com/api/pricing/) và [tokenizer](https://platform.openai.com/tokenizer)

## 12. Bản đồ nguồn trong thư mục

Mỗi liên kết dưới đây dẫn tới transcript bài tương ứng; `Summary.txt` và PDF nằm cùng thư mục.

| Chương/bài | Kiến thức chính |
|---|---|
| [1.1 What is the OpenAI API?](<1. Introduction to the OpenAI API/1.What is the OpenAI API?/Transcript.txt>) | API, request/response, OpenAI, ChatGPT, tích hợp ứng dụng |
| [1.2 Making requests to the OpenAI API](<1. Introduction to the OpenAI API/2.Making requests to the OpenAI API/Transcript.txt>) | Endpoint, key, chi phí, Python client, cấu trúc response |
| [2.1 Summarizing and editing text](<2.Prompting OpenAI Models/1.Summarizing and editing text/Transcript.txt>) | Chỉnh sửa, tóm tắt, f-string, token, output cap và cost |
| [2.2 Text generation](<2.Prompting OpenAI Models/2.Text generation/Transcript.txt>) | Sinh text, temperature, tagline, mô tả sản phẩm |
| [2.3 Shot prompting](<2.Prompting OpenAI Models/3.Shot prompting/Transcript.txt>) | Zero-/one-/few-shot, sentiment và phân loại |
| [3.1 Chat roles and system messages](<3.Building Conversations with the OpenAI API/1.Chat roles and system messages/Transcript.txt>) | Single/multi-turn, roles, system instruction, guardrail |
| [3.2 Utilizing the assistant role](<3.Building Conversations with the OpenAI API/2.Utilizing the assistant role/Transcript.txt>) | Ví dụ user–assistant, vị trí đặt ví dụ và format |
| [3.3 Multi-turn conversations with GPT](<3.Building Conversations with the OpenAI API/3.Multi-turn conversations with GPT/Transcript.txt>) | Lưu, nối và gửi lại conversation history |
