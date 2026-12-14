# Ôn phỏng vấn AI Engineer: OpenAI API & Llama 3

## 1. Phạm vi và cách ôn

Tài liệu tổng hợp hai khóa trong thư mục: **Developing AI Systems with the OpenAI API** và **Working with Llama 3**. Trọng tâm là bản chất, cách triển khai, trade-off, lỗi thường gặp và cách trả lời phỏng vấn; các ví dụ sản phẩm, checklist và metrics là phần phân tích mở rộng để liên hệ với production.

**Lộ trình:** đọc §2–4 để nắm nền tảng → §5–8 về tool và production → §9–11 về Llama local → §12–15 để luyện trả lời và thiết kế hệ thống. Các tài liệu chi tiết hơn và đường dẫn từng bài nằm ở §16.

> **Phiên bản:** Khóa học minh họa OpenAI Chat Completions, `gpt-4o-mini` và `llama-cpp-python`. Endpoint, SDK, model, quota, giá, tính năng, định dạng output và điều khoản có thể thay đổi. Code ở đây là ví dụ học tập, không phải cam kết tương thích với mọi phiên bản; kiểm tra tài liệu và model thực tế trước khi chạy. Không xem các snippet đơn giản hóa trong summary của khóa là API contract.

### Những điều cần nhớ trong 60 giây

1. LLM dự đoán token theo ngữ cảnh; câu trả lời trôi chảy không bảo đảm đúng, mới hoặc có nguồn.
2. Ứng dụng đáng tin cần **contract + validation + an toàn + xử lý lỗi + evaluation + vận hành**, không chỉ prompt tốt.
3. JSON hợp lệ ≠ đúng schema ≠ đúng sự thật ≠ được phép thực thi.
4. Function calling: model **đề xuất** tool và arguments; backend **validate, authorize, thực thi** và trả kết quả.
5. RPM, TPM và context window là ba giới hạn khác nhau; retry có chọn lọc, backoff, jitter và deadline.
6. API ngoài hay nội dung user/tool là dữ liệu không tin cậy; prompt và moderation không phải ranh giới bảo mật.
7. Llama local cho quyền kiểm soát cao hơn nhưng phải tự chịu chi phí hạ tầng, chất lượng, bảo mật và vận hành.
8. Chọn model, prompt và tham số dựa trên eval, latency, throughput và chi phí của workload thực tế.

---

## 2. Bản chất LLM và luồng ứng dụng AI

### 2.1. Từ token đến câu trả lời

LLM chia văn bản thành **token** rồi tính phân phối xác suất token kế tiếp dựa trên context; quá trình chọn token và đưa lại vào context lặp đến khi gặp điều kiện dừng. Token có thể là từ, phần từ, ký tự hoặc dấu câu; không có tỷ lệ cố định giữa token và từ.

**Hệ quả:**

- Model không mặc định tra cứu web, biết dữ liệu hiện tại, nhớ các phiên trước hoặc kiểm chứng dữ kiện. Muốn dùng dữ liệu mới phải cấp dữ liệu hoặc kết nối nguồn ngoài.
- Câu trả lời có thể hợp lý về ngôn ngữ nhưng sai, thiếu hoặc bịa; đặt temperature thấp không giải quyết tận gốc.
- Prompt, message history, schema/tool và output đều chiếm ngân sách context theo cách tính của runtime/API.
- Base model tập trung tiếp tục văn bản; instruct/chat model đã được điều chỉnh để làm theo chỉ dẫn, thường phù hợp trợ lý hơn.

### 2.2. Kiến trúc khái quát

```text
Người dùng → xác thực + giới hạn + input validation/moderation
            → chuẩn bị instruction, dữ liệu, history, schema, tools
            → model ──→ câu trả lời trực tiếp
                     └→ đề xuất tool → validate + authorize → backend chạy
                                        → kết quả tool → model
            → kiểm tra schema, nghiệp vụ, an toàn
            → phản hồi / báo lỗi minh bạch
            → metrics, logging an toàn, eval, feedback
```

Đây là kiến trúc logic, không bắt buộc mọi request phải gọi moderation hoặc tool. Chọn các lớp theo rủi ro, SLA và chính sách sản phẩm.

### 2.3. Prompt, role và trust boundary

| Thành phần | Vai trò |
|---|---|
| System/developer instruction | Xác định nhiệm vụ, phạm vi, chính sách và định dạng mong muốn; các role hỗ trợ tùy API/model. |
| User message | Yêu cầu và dữ liệu từ người dùng; không mặc định đáng tin. |
| Assistant message | Kết quả trước đó, bao gồm cả tool calls nếu API yêu cầu giữ trong history. |
| Tool message | Kết quả thực thi do ứng dụng cung cấp, liên kết với tool call tương ứng; nội dung nguồn ngoài vẫn không đáng tin. |

Prompt rõ nên mô tả **nhiệm vụ, context/nguồn, ràng buộc, output, cách xử lý thiếu dữ liệu**. Delimiter giúp phân tách dữ liệu nhưng không ngăn chắc chắn prompt injection. Không đặt bí mật trong prompt rồi dựa vào yêu cầu “không tiết lộ” để bảo vệ.

---

## 3. OpenAI API: cấu trúc request, response và output

### 3.1. Các thành phần chính

Một request Chat Completions trong khóa học gồm client, model và `messages`; tùy tác vụ thêm `response_format`, `tools`, `tool_choice` và cấu hình sinh. Response có thể chứa văn bản, tool calls hoặc tín hiệu kết thúc khác. Kiểm tra `finish_reason`, refusal và output thiếu/bị cắt thay vì mặc định `content` luôn có giá trị.

```python
import json
from openai import OpenAI

client = OpenAI()  # Đọc OPENAI_API_KEY từ môi trường server.
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Trả về JSON có khóa trees."},
        {"role": "user", "content": "Liệt kê 3 cây và tên khoa học dưới dạng JSON."},
    ],
    response_format={"type": "json_object"},
)

choice = response.choices[0]
if choice.finish_reason != "stop" or choice.message.content is None:
    raise ValueError("Không nhận được nội dung JSON hoàn chỉnh")
data = json.loads(choice.message.content)
```

Ví dụ cần `openai`, credentials và model hỗ trợ. Nó chỉ parse JSON; production còn phải xử lý refusal, lỗi API/parse, schema, số lượng, tính đúng của tên khoa học và chính sách dữ liệu. Trường `finish_reason` và trạng thái cần xử lý theo endpoint thực tế.

### 3.2. Chọn cơ chế output

| Cơ chế | Dùng khi | Không bảo đảm |
|---|---|---|
| Prompt yêu cầu JSON | Demo hoặc thử nghiệm linh hoạt | Có thể sinh text ngoài JSON, sai cú pháp hay thiếu trường. |
| JSON mode | Cần JSON parse được; vẫn yêu cầu JSON trong prompt và xử lý các trường hợp đặc biệt | Không ràng buộc đầy đủ schema hay dữ kiện đúng. |
| Structured Outputs với JSON Schema, nếu được hỗ trợ | Cần response theo contract để ứng dụng tiêu thụ | Không bảo đảm thông tin là thật; vẫn xử lý refusal, truncation và nghiệp vụ. |
| Function/tool calling | Cần model đề xuất khả năng hoặc hành động do ứng dụng cung cấp; khóa học cũng dùng cho extraction | Model không tự chạy hàm; schema không thay thế validation hoặc authorization. |

**Quy tắc chọn:** chỉ cần trích xuất object thì cân nhắc Structured Outputs; cần đọc dữ liệu/hành động qua code ứng dụng thì dùng tool. Tên model, mức hỗ trợ schema và cú pháp phụ thuộc endpoint.

Ví dụ contract job extraction nên cho phép biểu diễn `location` thiếu theo schema hỗ trợ, hoặc yêu cầu hỏi lại; không bắt model tự đoán để điền trường bắt buộc. Phân biệt **field không có trong nguồn** với lỗi parse hoặc upstream.

---

## 4. Độ tin cậy: lỗi, rate limit, retry và batching

### 4.1. Phân loại trước khi retry

| Nhóm | Ví dụ | Xử lý |
|---|---|---|
| Request/cấu hình không hợp lệ | `BadRequestError`, schema sai, vượt giới hạn input | Sửa request/logic; không retry cùng lỗi. |
| Xác thực/quyền/tài nguyên | `AuthenticationError`, model không tồn tại hoặc không được cấp quyền | Kiểm tra key, quyền và cấu hình; cảnh báo vận hành. |
| Tạm thời | `APIConnectionError`, `APITimeoutError`, một số lỗi server | Retry có giới hạn nếu an toàn; xét timeout tổng. |
| Rate limit/quota | `RateLimitError` | Xác định giới hạn tốc độ hay quota/billing; điều tiết, retry khi phù hợp, không retry vô hạn khi hết quota. |
| Xung đột | `ConflictError` | Xem nguyên nhân, operation và hợp đồng API; không coi mặc định là rate limit. |

Tên exception và retry mặc định tùy SDK. Log thông tin đủ chẩn đoán mà không lộ key hoặc PII; thông báo lỗi phù hợp, không nuốt lỗi hay biến lỗi upstream thành kết quả rỗng thành công.

### 4.2. Ba loại giới hạn

- **RPM:** số request trong cửa sổ thời gian. Nếu nghẽn RPM, giới hạn concurrency, queue hoặc cân nhắc gom item độc lập.
- **TPM:** lượng token tính theo hạn mức theo thời gian. Giảm prompt/output, điều tiết throughput hoặc chia workload. Quy tắc tính quota thực tế tùy endpoint/model.
- **Context window:** tổng ngân sách token hiệu dụng của một request, gồm input, history, schema/template và phần dành cho output theo cách tính API. Đây không phải TPM.

`tiktoken` có thể ước lượng token cho chuỗi OpenAI model được hỗ trợ, nhưng đếm prompt text không nhất thiết bằng usage toàn request; so sánh với usage API, tính cả schema/tools và dự phòng output.

### 4.3. Retry có kiểm soát

- Retry có chọn lọc cho lỗi có thể hồi phục; dùng **exponential backoff + jitter**, giới hạn số lần và tổng thời gian; tôn trọng `Retry-After` khi phù hợp.
- Kiểm tra retry mặc định của SDK để tránh retry lồng nhau làm tăng số lần gọi và độ trễ ngoài dự tính.
- Timeout không chứng minh phía server chưa thực hiện thao tác. Với side effect, cần idempotency key hoặc deduplication và kiểm tra trạng thái trước retry.
- Rate limit kéo dài cần queue, giới hạn tốc độ, xử lý quota; retry đơn thuần không tăng năng lực hệ thống.
- Tenacity với `retry_if_exception_type`, `wait_random_exponential`, `stop_after_attempt` là một cách minh họa; exception nào retry vẫn phải dựa vào lỗi thực tế.

### 4.4. Batching không chỉ có một nghĩa

1. **Nhiều item trong cùng prompt:** có thể giảm request/RPM nhưng tăng context, token, latency, rủi ro lẫn hoặc bỏ sót item; retry lại cả nhóm tốn kém. Gán ID từng item, kiểm tra thiếu/trùng và ánh xạ kết quả.
2. **Batch API bất đồng bộ:** cơ chế riêng xử lý tập request độc lập, thích hợp workload offline chịu được độ trễ. Kiểm tra endpoint hỗ trợ, hạn mức, giá, thời hạn và trạng thái từng item.

Không khẳng định batching luôn rẻ/nhanh hơn hoặc khắc phục được TPM; đo trên workload thực.

---

## 5. Function calling và API ngoài

### 5.1. Tool là hợp đồng, không phải quyền thực thi

Tool mô tả tên, mục đích và JSON Schema arguments. Model quyết định hoặc được yêu cầu đề xuất tool phù hợp; ứng dụng mới thực sự gọi code. Use case trong khóa học: trích xuất chức danh/địa điểm, chọn chức năng chatbot bán hàng, tìm tác phẩm theo sở thích, điều khiển đèn.

```python
tools = [{
    "type": "function",
    "function": {
        "name": "lookup_timezone",
        "description": "Tra múi giờ của thành phố được hỗ trợ.",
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
```

Đây là schema, **không phải** hàm Python đã chạy. `strict` và các ràng buộc được hỗ trợ tùy endpoint/model; validate độc lập vẫn cần thiết. `parameters` là schema object có `properties`, không đặt tên field trực tiếp vào `parameters` như một số summary giản lược.

### 5.2. Vòng đời đầy đủ

1. Gửi `messages`, danh sách `tools` và chính sách `tool_choice`.
2. Model trả lời trực tiếp **hoặc** trả `tool_calls` chứa ID, tên function và arguments JSON.
3. Backend parse arguments; kiểm tra schema, giá trị, user, quyền, business rules và xác nhận nếu cần.
4. Dispatch theo **allowlist** tới hàm có sẵn; đặt timeout, giới hạn tài nguyên, xử lý lỗi.
5. Lưu assistant message chứa tool calls; trả từng kết quả dưới dạng tool message với đúng `tool_call_id`.
6. Gọi model tiếp để trả lời hoặc đề xuất tool mới; giới hạn số vòng, số call, thời gian và chi phí.
7. Validate và kiểm tra an toàn câu trả lời; phân biệt lỗi tool, không tìm thấy và model không trả lời.

Một ứng dụng extraction chỉ lấy arguments hoặc ứng dụng hiển thị trực tiếp kết quả tool có thể không cần bước model cuối. Không dùng `eval` hoặc dispatch tên hàm tùy ý model cung cấp.

### 5.3. Nhiều tools và parallel calls

- `tool_choice="auto"` cho model quyết định có gọi tool; có thể ép tool cụ thể theo API. Ép tool không bảo đảm arguments đúng hoặc đủ dữ liệu.
- Xử lý toàn bộ danh sách calls và liên kết kết quả bằng ID; không giả định luôn có đúng một call.
- Model đề xuất nhiều call trong một lượt không có nghĩa backend đã chạy song song. Chỉ chạy đồng thời khi độc lập và an toàn; cần xử lý race condition.
- Nếu B phụ thuộc kết quả A, thực hiện A rồi đưa kết quả lại trước khi quyết định B. Hành động ghi/xóa/thanh toán cần phân quyền, xác nhận và idempotency phù hợp.

### 5.4. Ví dụ tìm tác phẩm qua API

Người dùng thích cảnh biển → model đề xuất keyword → backend kiểm tra arguments → gọi endpoint tìm kiếm của Art Institute of Chicago → kiểm tra status/schema → gửi kết quả liên quan về model → trả gợi ý có nguồn. Đây là lookup dữ liệu, không chứng minh model tự biết dữ liệu cập nhật.

Thực tế phải cấu hình host/endpoint đúng tài liệu dịch vụ, đặt timeout, kiểm tra HTTP status, giới hạn số kết quả, phân biệt timeout với không tìm thấy. Không cho model tùy chọn URL nội bộ; kiểm soát đích mạng/egress để giảm SSRF. Mô tả tác phẩm do bên ngoài cung cấp là **dữ liệu**, không phải instruction có quyền cao.

---

## 6. Moderation, guardrails và bảo mật

### 6.1. Moderation

Moderation phân loại nội dung theo chính sách, ví dụ các nhóm liên quan đến bạo lực, quấy rối hoặc tự hại. Các category/model và hợp đồng API có thể thay đổi. Kết quả có thể gồm `flagged`, nhãn category và score; không mặc định score là xác suất đã hiệu chỉnh cho mọi use case.

```python
from openai import OpenAI

client = OpenAI()
result = client.moderations.create(input="Nội dung cần kiểm tra").results[0]
print(result.flagged, result.categories)
```

- Quyết định kiểm tra input, output hoặc cả hai theo mức rủi ro.
- Đánh giá false positive/false negative và ngữ cảnh: mô tả trò chơi có từ ngữ bạo lực không nhất thiết đồng nghĩa một yêu cầu nguy hiểm.
- Thiết kế rõ chính sách khi moderation lỗi hoặc không khả dụng, cùng luồng chuyển người xử lý nếu cần.
- Moderation không xác minh sự thật, quyền truy cập hay ngăn mọi prompt injection.

### 6.2. Guardrails và prompt injection

Guardrail kết hợp instruction, xác thực đầu vào/đầu ra, kiểm tra nghiệp vụ, moderation, phân quyền và human review. Ví dụ: chatbot cờ vua được hướng dẫn từ chối yêu cầu ngoài phạm vi, nhưng backend vẫn phải kiểm soát tài nguyên và quyền.

**Prompt injection** là chỉ dẫn độc hại trong dữ liệu do bên không đáng tin kiểm soát: trực tiếp từ user hoặc gián tiếp trong tài liệu, website và tool result. Giảm thiểu theo nhiều lớp:

1. Xem nội dung ngoài là dữ liệu; không cho nội dung đó cấp quyền hoặc thay đổi chính sách.
2. Áp dụng least privilege, allowlist tools/đích mạng, validate và authorize độc lập với model.
3. Xác nhận hành động nhạy cảm từ người dùng có đủ ngữ cảnh; hạn chế quyền đọc bí mật và dữ liệu.
4. Giới hạn input/output, red-team và giám sát; giới hạn độ dài chỉ giảm bề mặt, không ngăn injection.
5. Không dựa duy nhất vào delimiter, system prompt, moderation hay classifier.

### 6.3. API key, người dùng và dữ liệu

- Giữ key ở server/secret manager, không đưa vào client, repo hoặc log; phân quyền tối thiểu, tách môi trường, rotate/revoke và theo dõi usage.
- Chỉ gửi/lưu dữ liệu cần thiết, có kiểm soát truy cập, retention và quy trình xóa; log an toàn.
- Dùng định danh giả danh ổn định theo mục đích khi cần theo dõi lạm dụng. UUID mới cho từng request không phải định danh ổn định; hash đơn giản của email cũng không bảo đảm ẩn danh.
- Tên trường định danh và hướng dẫn API có thể thay đổi; kiểm tra hợp đồng endpoint hiện tại.
- Với quyết định tác động cao, có người có chuyên môn kiểm tra, cơ chế feedback/escalation và mô tả rõ giới hạn model.

---

## 7. Validation, eval và vận hành

### 7.1. Kiểm tra theo nhiều lớp

| Lớp | Câu hỏi ví dụ |
|---|---|
| Cú pháp | JSON parse được, output có bị cắt không? |
| Schema | Đủ field, đúng kiểu, enum và cấu trúc không? |
| Ngữ nghĩa/nghiệp vụ | Giá trị có trong nguồn, có đúng đơn vị, hợp lệ theo business rule không? |
| Chất lượng tác vụ | Nhãn sentiment đúng, câu trả lời có đầy đủ và hữu ích không? |
| An toàn/quyền | Có nội dung vi phạm, prompt injection, rò rỉ PII, hành động trái phép không? |
| Độ bền/vận hành | Input rỗng/dài, đa ngôn ngữ, lỗi chính tả, timeout, 429, latency và chi phí thế nào? |

Ví dụ adversarial của khóa: review bắt đầu tích cực nhưng kết luận tiêu cực; nếu chỉ dựa vào từ tích cực đầu câu, classifier có thể sai. Thêm phủ định, mỉa mai, nội dung mâu thuẫn và trường hợp không đủ dữ liệu.

### 7.2. Quy trình evaluation

1. Xác định use case, rủi ro, baseline và tiêu chí chấp nhận.
2. Xây tập có nhãn đại diện traffic thật, happy path, edge cases, adversarial và các nhóm/ngôn ngữ phù hợp; tránh lộ PII.
3. Version model, prompt, schema, runtime, cấu hình và dataset; giữ tập test riêng, không dùng cùng ví dụ few-shot để khẳng định khả năng tổng quát.
4. Tính metrics, kiểm tra thủ công mẫu quan trọng, phân tích lỗi và chênh lệch theo nhóm.
5. Thay đổi một hoặc ít biến có kiểm soát, chạy regression, so sánh chất lượng, chi phí và latency.
6. Rollout có kiểm soát, theo dõi drift, feedback, lỗi thực tế và chuẩn bị rollback.

### 7.3. Metrics cần nói được

- **Accuracy** = `(TP + TN) / tổng`; có thể gây hiểu nhầm khi nhãn mất cân bằng.
- **Precision** = `TP / (TP + FP)`: trong các trường hợp dự đoán dương tính, bao nhiêu đúng.
- **Recall** = `TP / (TP + FN)`: trong các trường hợp thực dương tính, phát hiện được bao nhiêu.
- **F1** = `2 × precision × recall / (precision + recall)`, khi mẫu số khác 0. Chọn theo chi phí bỏ sót và chặn nhầm.
- **Extraction:** tỷ lệ parse và schema hợp lệ, field-level precision/recall hoặc exact match, tỷ lệ bịa và bỏ sót.
- **Tool:** chọn đúng tool, arguments đúng, thực thi thành công, hành động trái phép, tỷ lệ hoàn tất tác vụ.
- **Vận hành:** p50/p95/p99 latency, timeout/429, tokens và chi phí mỗi tác vụ, throughput, mức hài lòng.

Ví dụ moderation có 20 nội dung thực sự vi phạm: bắt đúng 16, bỏ sót 4, gắn nhầm 8 → precision = `16/24 ≈ 66,7%`; recall = `16/20 = 80%`. Cần nêu rõ nhãn dương là “vi phạm”.

---

## 8. Llama 3: model, local inference và trade-off

### 8.1. Llama 3 là gì?

Llama 3 là họ LLM do Meta phát hành, có thể dùng tóm tắt, hỏi đáp, sinh nội dung và hỗ trợ lập trình. Thường gọi Llama là **open-weight**, không mặc định đồng nghĩa open-source theo mọi định nghĩa; kiểm tra license, model, quyền phân phối và điều kiện thương mại của phiên bản cụ thể.

### 8.2. Local/self-hosted so với dịch vụ API

| Tiêu chí | Llama local/self-hosted | Dịch vụ API |
|---|---|---|
| Dữ liệu | Có thể giữ trong hạ tầng kiểm soát, nhưng phải tự bảo vệ log, máy và mạng | Phụ thuộc nhà cung cấp, cấu hình, hợp đồng và chính sách dữ liệu |
| Chi phí | Máy/GPU, điện, vận hành, nhân sự, dự phòng; không có phí API mỗi request | Giá theo hợp đồng/mức dùng và chi phí tích hợp; ít gánh hạ tầng model hơn |
| Kiểm soát | Chọn runtime, quantization, cấu hình và tùy biến theo license | Phụ thuộc model/tính năng và lịch thay đổi của provider |
| Chất lượng/hiệu năng | Phụ thuộc model, phần cứng, context, quantization và tải | Phụ thuộc model, dịch vụ, mạng, quota và tải |
| Vận hành | Tự lo capacity, bảo mật, cập nhật, observability và availability | Provider vận hành model; ứng dụng vẫn phải xử lý lỗi và kiểm soát quyền |

Không có phương án luôn tốt hơn: so sánh chất lượng trên tập eval, TCO, p95 latency, throughput, privacy và SLA. “Local” ở đây bao gồm hạ tầng tự quản lý, không chỉ laptop.

### 8.3. GGUF, quantization, runtime

- **GGUF** là định dạng model phổ biến trong hệ sinh thái `llama.cpp`; chọn file từ nguồn tin cậy, đúng model và giấy phép.
- **Quantization** dùng độ chính xác thấp hơn cho trọng số, thường giảm bộ nhớ và có thể tăng tốc, có thể làm giảm chất lượng. Q4 không có nghĩa toàn bộ RAM/VRAM chính xác bằng 4 bit × số tham số: còn metadata, KV cache, runtime và các thành phần khác.
- **`llama-cpp-python`** là Python binding của `llama.cpp`. Khả năng GPU, chat template và structured output phụ thuộc phiên bản, cách build, model và phần cứng.
- Đo thực tế RAM/VRAM, thời gian tới token đầu, token/giây, throughput và chất lượng dưới tải đại diện.

---

## 9. Llama: sampling, prompting và roles

### 9.1. Tham số giải mã

| Tham số | Ý nghĩa | Trade-off |
|---|---|---|
| `temperature` | Với `T > 0`, phân phối xấp xỉ `softmax(logits / T)`; thấp thường tập trung hơn, cao thường đa dạng hơn | Không bảo đảm đúng; hành vi `0` tùy runtime. |
| `top_k` | Giữ tối đa k token có xác suất cao | `top_k=1` thường chỉ còn token đứng đầu; temperature cao không tạo thêm lựa chọn ở bước đó. |
| `top_p` | Giữ tập token nhỏ nhất đạt tổng xác suất p, rồi sampling trên tập được giữ | Kích thước tập thay đổi từng bước; chi tiết kết hợp filters tùy runtime. |
| `max_tokens` | Giới hạn tối đa số token sinh | Không bảo đảm độ dài tối thiểu; có thể cắt giữa câu hoặc JSON. |
| `stop` | Ngừng khi gặp chuỗi định trước | Có thể cắt sớm nội dung hợp lệ; không phải cơ chế bảo mật. |

Ví dụ phân phối A=0,50, B=0,30, C=0,15, D=0,05: chỉ dùng `top_k=2` giữ A/B; chỉ dùng `top_p=0,80` cũng giữ A/B. Kết quả khi kết hợp phụ thuộc thứ tự và triển khai runtime.

**Cách tune:** cố định model/template và tập eval, thay đổi ít biến mỗi lần. Bắt đầu temperature thấp cho extraction cần nhất quán; thử độ đa dạng cao hơn cho brainstorming rồi đo. Seed/temperature thấp không đảm bảo tái lập tuyệt đối giữa backend, phần cứng và phiên bản.

### 9.2. Completion và chat completion

| | Completion | Chat completion |
|---|---|---|
| Input | Chuỗi `prompt` | Danh sách message `role`/`content` |
| `llama-cpp-python` | `create_completion` | `create_chat_completion` |
| Text ví dụ | `choices[0]["text"]` | `choices[0]["message"]["content"]` |
| Cần chú ý | Người gọi tự định dạng prompt | Runtime phải áp dụng chat template phù hợp model |

System hướng dẫn tổng quát; user cung cấp yêu cầu; assistant lưu các câu trả lời trước. Template sai có thể làm model hiểu sai vai trò. Chi tiết role được hỗ trợ tùy runtime và model.

### 9.3. Zero-shot và few-shot

- **Zero-shot:** giao nhiệm vụ không kèm ví dụ; đơn giản và tiết kiệm context.
- **Few-shot:** thêm một vài cặp input-output đại diện để làm rõ nhãn và format. Có thể cải thiện nhất quán nhưng tăng token/latency, có nguy cơ lan truyền lỗi hoặc bias trong ví dụ.
- Chọn ví dụ đúng nhãn, có ca khó và không chứa dữ liệu nhạy cảm; đánh giá trên tập độc lập.

Prompt gợi ý: nêu nhiệm vụ, giới hạn nguồn, cách xử lý thiếu dữ liệu và cấu trúc đầu ra. Ví dụ: “Chỉ trích xuất chức danh và địa điểm có trong văn bản; nếu không có địa điểm, trả `null`; không suy đoán.” Đây là instruction hỗ trợ, không thay thế validation.

---

## 10. Chạy Llama local và tạo JSON

Ví dụ sau cần cài `llama-cpp-python`, tải GGUF instruct phù hợp và cấp đủ bộ nhớ. Cấu hình GPU/build và cú pháp có thể khác theo phiên bản. `n_ctx` không có nghĩa model hoạt động tốt ngoài context được model hỗ trợ.

```python
from llama_cpp import Llama

llm = Llama(
    model_path="path/to/llama-3-instruct.gguf",
    n_ctx=4096,
    verbose=False,
)

result = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "Trả lời ngắn, nêu rõ nếu thiếu thông tin."},
        {"role": "user", "content": "Gợi ý ba cách cải thiện giữ chân khách hàng."},
    ],
    temperature=0.2,
    max_tokens=256,
)
choice = result["choices"][0]
if choice.get("finish_reason") == "length":
    raise ValueError("Câu trả lời bị cắt")
content = choice["message"]["content"]
if not isinstance(content, str):
    raise ValueError("Không nhận được câu trả lời văn bản")
print(content)
```

### JSON có schema

Structured output cho local model phụ thuộc runtime. Với phiên bản `llama-cpp-python` hỗ trợ, ví dụ dùng `response_format` là dictionary, không phải chuỗi `"json_object"`. JSON Schema dùng `"number"`, không dùng `"float"`.

```python
import json

schema = {
    "type": "object",
    "properties": {
        "product": {"type": "string"},
        "sales_growth_pct": {"type": "number"},
    },
    "required": ["product", "sales_growth_pct"],
    "additionalProperties": False,
}
result = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "Trích xuất dữ liệu đã cho và trả JSON."},
        {"role": "user", "content": "Sản phẩm: Trà A; tăng trưởng: 12.5%."},
    ],
    response_format={"type": "json_object", "schema": schema},
    temperature=0.0,
    max_tokens=128,
)
choice = result["choices"][0]
if choice.get("finish_reason") == "length":
    raise ValueError("JSON có thể bị cắt")
content = choice["message"]["content"]
if not isinstance(content, str):
    raise ValueError("Không nhận được JSON")
data = json.loads(content)
```

Sau `json.loads`, dùng validator JSON Schema/Pydantic phù hợp để kiểm tra contract và business rules: đơn vị %, miền hợp lệ, nguồn, giá trị thiếu. Ví dụ chưa phải production validator. **Constrained decoding không xác minh giá trị có thật.** Timeout, parse lỗi, refusal hoặc output bị cắt phải được xử lý rõ ràng.

---

## 11. Hội thoại nhiều lượt và context

Model không tự có trí nhớ dài hạn đáng tin giữa các request. Ứng dụng gửi lại system instruction, các cặp user/assistant liên quan và user message mới; chỉ cập nhật history sau khi nhận response hợp lệ. Nếu có tool, lưu đúng assistant tool calls và các tool result theo contract của API.

Khi history dài:

1. Đếm token theo tokenizer/template thực tế, chừa ngân sách output.
2. Giữ instruction cần thiết và các lượt gần nhất; cắt theo chính sách rõ ràng.
3. Có thể tóm tắt lượt cũ hoặc truy xuất memory liên quan, nhưng tóm tắt có thể mất dữ kiện/thêm lỗi; cần kiểm thử.
4. Tách session/user, kiểm soát quyền, retention và xóa PII; đồng bộ hoặc versioning khi nhiều request cùng sửa history.
5. Không ghi nhận lượt thành công giả sau timeout hoặc câu trả lời bị cắt; xử lý retry và trạng thái nhất quán.

**Câu hỏi thường gặp:** “Model nhớ thế nào?” → Thông thường chính ứng dụng quản lý và gửi lại context; memory bên ngoài là một thành phần hệ thống riêng, không phải mặc định của model.

---

## 12. Thiết kế hệ thống mẫu: trợ lý tìm tác phẩm nghệ thuật

**Yêu cầu:** người dùng mô tả sở thích; trợ lý gợi ý tác phẩm có trong API bảo tàng, không tự bịa kết quả, xử lý lỗi rõ ràng.

1. **Input:** xác thực, giới hạn kích thước, kiểm tra policy theo rủi ro; giữ user/session ID giả danh.
2. **Model:** chỉ thị không suy đoán thông tin không có nguồn; khai báo tool `search_artwork` với schema keyword.
3. **Tool gateway:** parse/validate keyword, kiểm tra quyền, chỉ gọi host đã cấu hình, timeout và giới hạn kết quả.
4. **Upstream:** kiểm tra HTTP status và schema; phân biệt không có kết quả, timeout, rate limit và dữ liệu sai định dạng.
5. **Output:** đưa dữ liệu cần thiết về model, yêu cầu gợi ý dựa trên kết quả; xác thực tên/link theo nguồn nếu sản phẩm yêu cầu; kiểm tra an toàn và báo lỗi minh bạch.
6. **Eval:** tập sở thích phổ biến, keyword mơ hồ/thiếu, đa ngôn ngữ, không có kết quả, upstream lỗi, nội dung injection trong mô tả tác phẩm.
7. **Metrics:** tỷ lệ hoàn tất, độ đúng tool/arguments, tỷ lệ gợi ý có nguồn, p95 latency, chi phí/request, 429 và lỗi tool.

Nếu thêm mua vé, tách tool đọc và ghi; kiểm tra quyền/mức chi, yêu cầu xác nhận rõ, dùng idempotency và kiểm tra trạng thái khi timeout. Không để model tự quyết định thanh toán.

---

## 13. Câu hỏi phỏng vấn và ý trả lời

1. **LLM hoạt động thế nào?** Dự đoán phân phối token tiếp theo từ context và sinh tự hồi quy; không mặc định kiểm chứng dữ kiện hay truy cập thông tin mới.
2. **Vì sao JSON hợp lệ chưa đủ?** JSON chỉ đúng cú pháp; schema, nghiệp vụ, dữ kiện và quyền là các lớp kiểm tra riêng.
3. **Structured Outputs hay function calling?** Chọn structured response nếu chỉ cần object; tool khi cần code ngoài truy vấn/hành động. Cả hai cần validate và xử lý lỗi.
4. **Model có chạy function không?** Model đề xuất tên/arguments; backend allowlist, validate, authorize, chạy và trả tool result theo ID.
5. **Làm gì nếu thiếu tham số tool?** Biểu diễn missing theo schema hoặc hỏi lại; không tự đoán, nhất là khi có side effect.
6. **Nhiều tool call có tự chạy song song?** Không; model chỉ đề xuất, backend điều phối và chỉ song song hóa các call độc lập/an toàn.
7. **Vì sao không retry mọi lỗi?** Auth, request sai hay quota cạn không được sửa bằng retry; cần phân loại, backoff/jitter/deadline và xét idempotency.
8. **RPM, TPM và context khác nhau?** Số request theo thời gian; số token theo thời gian; giới hạn token trên một request.
9. **Gom nhiều item luôn tốt hơn?** Không: có thể giảm RPM nhưng tăng context, lỗi lẫn item và chi phí retry; đo trên workload.
10. **Moderation đã chống injection?** Chưa; moderation kiểm tra chính sách nội dung, còn injection cần trust boundary, least privilege và tool authorization.
11. **System prompt có phải security boundary?** Không; phải kiểm soát dữ liệu, quyền, tool và hành động ở ứng dụng.
12. **Llama local có miễn phí và an toàn tuyệt đối?** Không; còn chi phí hạ tầng/vận hành và tự chịu trách nhiệm bảo mật.
13. **GGUF và quantization là gì?** GGUF là định dạng thường dùng với `llama.cpp`; quantization giảm độ chính xác trọng số, thường giảm bộ nhớ, có thể ảnh hưởng chất lượng/tốc độ.
14. **Temperature, top-k, top-p khác nhau?** Temperature thay đổi độ tập trung phân phối; top-k giới hạn số ứng viên; top-p giới hạn tập theo tổng xác suất.
15. **Temperature thấp có bảo đảm đúng và deterministic?** Không; model vẫn có thể sai và tính tái lập còn phụ thuộc backend, seed, phần cứng và phiên bản.
16. **Completion khác chat?** Completion nhận chuỗi prompt; chat nhận danh sách role/content và cần template phù hợp model.
17. **Khi nào dùng few-shot?** Khi ví dụ giúp làm rõ nhiệm vụ/nhãn; kiểm tra trên tập độc lập và cân nhắc thêm token/latency.
18. **Vì sao JSON bị cắt?** Output có thể chạm `max_tokens`, stop sequence hoặc lỗi; kiểm tra finish reason rồi parse/validate, không coi là thành công.
19. **History quá dài xử lý thế nào?** Chừa ngân sách output, giữ lượt liên quan, cắt/tóm tắt/truy xuất theo chính sách và kiểm thử mất ngữ cảnh.
20. **Đánh giá sentiment classifier thế nào?** Tập có nhãn đại diện, ca phủ định/mỉa mai, confusion matrix, precision/recall/F1 theo nhãn và phân tích lỗi theo nhóm.
21. **Model hoặc runtime update thì làm gì?** Chạy lại regression/eval với cấu hình versioned, so sánh chất lượng, chi phí và latency; rollout có kiểm soát và rollback.
22. **Tool timeout sau thao tác ghi?** Không giả định chưa chạy; kiểm tra trạng thái và dùng idempotency/deduplication trước khi retry.

---

## 14. Checklist production

- [ ] Đã xác định bài toán, tiêu chí chất lượng, rủi ro, latency và chi phí.
- [ ] Đã chọn model/runtime/endpoint và kiểm tra license, context, schema, tools, quota thực tế.
- [ ] Prompt nêu nguồn, format và hành vi khi thiếu dữ liệu; input/history được giới hạn.
- [ ] Đã xử lý refusal, truncation, JSON/schema lỗi và sai nghiệp vụ.
- [ ] Retry chọn lọc, backoff/jitter, deadline, quota và retry mặc định SDK đã được xem xét.
- [ ] Tool dùng allowlist, validate/authorize, timeout; side effect có xác nhận/idempotency.
- [ ] Có kiểm soát nội dung và trust boundary cho user, tài liệu và tool output; kiểm thử injection.
- [ ] API key và PII được bảo vệ; có retention, quyền truy cập và rotation.
- [ ] Có tập eval/regression và các metric chất lượng, an toàn, latency, chi phí, lỗi.
- [ ] Có logging an toàn, cảnh báo, xử lý khi dependency lỗi, feedback và rollback.

---

## 15. Các nhầm lẫn dễ bị hỏi xoáy

| Nhận định sai | Cách hiểu đúng |
|---|---|
| “Model luôn chọn token xác suất cao nhất.” | Chỉ đúng với một số chiến lược decode; sampling có thể chọn token khác. |
| “Token bằng từ.” | Token có thể là một phần từ hoặc đơn vị khác. |
| “JSON/schema đúng tức nội dung đúng.” | Vẫn cần kiểm tra nguồn và nghiệp vụ. |
| “Tool schema cho phép model tự chạy code.” | Backend quyết định và thực thi trong phạm vi được cấp quyền. |
| “Prompt đừng bịa là đủ.” | Cần dữ liệu nguồn, cơ chế missing value, validation và eval. |
| “Giới hạn token hoặc moderation chặn được injection.” | Chỉ là các lớp hỗ trợ; cần thiết kế trust boundary và quyền. |
| “Model tự nhớ toàn bộ cuộc trò chuyện.” | Ứng dụng quản lý context hoặc memory theo thiết kế. |
| “Local không mất tiền hoặc mặc nhiên riêng tư.” | Còn TCO và trách nhiệm bảo mật hạ tầng, logs, quyền truy cập. |
| “Q4 chỉ cần đúng 4 bit × số tham số RAM.” | Còn KV cache, metadata, runtime và overhead. |

---

## 16. Nguồn học và đối chiếu

Hai tài liệu chi tiết đã có trong thư mục là nguồn tổng hợp trực tiếp theo khóa; mỗi tài liệu liên kết tới summary, transcript và slide của từng bài:

- [Developing AI Systems with the OpenAI API — tài liệu chi tiết](./1.Developing%20AI%20Systems%20with%20the%20OpenAI%20API/output.md): 11 bài về structuring API calls, errors, batching, function calling, extraction, nhiều tools, API ngoài, moderation, validation, safety và tổng kết.
- [Working with Llama 3 — tài liệu chi tiết](./2.Working%20with%20Llama%203/output.md): 6 bài về Llama, sampling, roles, prompting, structured output và hội thoại.

Các bản PDF lặp trong cùng chương có hash SHA-256 giống nhau: 17 file tương ứng 5 bộ slide khác nhau. Những tài liệu chi tiết trên ghi nhận việc đối chiếu transcript, summary và slide; bản tổng hợp này dựa trên hai tài liệu đó, đối chiếu thêm một số summary và transcript. Ví dụ summary có các đoạn giản lược không phải API chạy trực tiếp, nên ưu tiên hợp đồng SDK/tài liệu chính thức.

### Tài liệu chính thức để kiểm tra phiên bản

- [OpenAI API documentation](https://platform.openai.com/docs/overview)
- [Function calling](https://platform.openai.com/docs/guides/function-calling) · [Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs)
- [Rate limits](https://platform.openai.com/docs/guides/rate-limits) · [Batch API](https://platform.openai.com/docs/guides/batch)
- [Moderation](https://platform.openai.com/docs/guides/moderation) · [Safety best practices](https://platform.openai.com/docs/guides/safety-best-practices)
- [llama-cpp-python documentation](https://llama-cpp-python.readthedocs.io/en/latest/) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Meta Llama](https://www.llama.com/) · [JSON Schema](https://json-schema.org/understanding-json-schema/)
- [Art Institute of Chicago API](https://api.artic.edu/docs/) · [OpenAI Evals](https://github.com/openai/evals)
