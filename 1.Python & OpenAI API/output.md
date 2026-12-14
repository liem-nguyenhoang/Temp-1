# Python & OpenAI API — Kiến thức cốt lõi cho phỏng vấn AI Engineer

## 1. Phạm vi và cách sử dụng

Tài liệu này tổng hợp hai khóa trong thư mục: **11 bài Python nền tảng** và **8 bài OpenAI API**, dựa trên summary và hai tài liệu tổng hợp theo từng khóa, vốn đã đối chiếu transcript và slide. Mục tiêu là hiểu bản chất, giải thích được trade-off và áp dụng vào bài toán AI; không chỉ học thuộc cú pháp.

- **Trọng tâm khóa học:** kiểu dữ liệu, cấu trúc dữ liệu, điều kiện/vòng lặp; request/response, prompt, token và hội thoại.
- **Mở rộng phỏng vấn:** sao chép object, độ phức tạp, Responses API, đánh giá chất lượng, an toàn và vận hành. Đây không phải toàn bộ nội dung của bài giảng.
- API, SDK, model, giá và quyền truy cập thay đổi theo thời gian. Kiểm tra tài liệu chính thức và cấu hình tài khoản trước khi chạy.
- Tài liệu này **không đủ cho toàn bộ phỏng vấn AI Engineer**: cần ôn thêm ML, deep learning, embeddings, RAG, vector database, agent và system design theo JD.

**Lộ trình:** đọc tóm tắt 60 giây → Python → OpenAI API → tình huống end-to-end → câu hỏi phỏng vấn → bài tập và checklist.

### Tóm tắt 60 giây

Python là ngôn ngữ đa dụng, dynamic typing, có hệ sinh thái AI mạnh. Chọn `list` cho dữ liệu có thứ tự, `dict` cho key-value, `set` cho phần tử duy nhất và `tuple` cho sequence không sửa trực tiếp. Dùng điều kiện và vòng lặp để xử lý dữ liệu; chú ý mutable object, validate input và lỗi biên.

OpenAI API cho phép ứng dụng gửi input, instruction và tham số tới model rồi xử lý response. Prompt tốt mô tả nhiệm vụ, dữ liệu, ràng buộc và định dạng; few-shot đưa ví dụ vào context nhưng không huấn luyện lại model. Chat nhiều lượt cần quản lý lịch sử/state và context window. Đầu ra vẫn cần được kiểm tra; production cần bảo vệ key, kiểm soát chi phí, lỗi, an toàn và đánh giá bằng dữ liệu thực tế.

---

## 2. Python: nền tảng cần nắm

### 2.1. Python, biến và kiểu dữ liệu

- Python có cú pháp dễ đọc, dùng trong tự động hóa, web, data và AI. File script `.py` có thể chạy bằng `python3 script.py`; `print()` giúp quan sát kết quả, `#` bắt đầu comment.
- Biến là **tên tham chiếu tới object**. `=` gán/rebind tên; `==` so sánh giá trị. Python dùng **dynamic typing**: kiểu gắn với object lúc chạy, không cần khai báo kiểu trước.
- Dùng tên rõ nghĩa theo `snake_case`; `type(value)` cho biết kiểu. Dynamic typing không có nghĩa là mọi phép toán giữa các kiểu đều hợp lệ.

| Kiểu | Ví dụ | Điểm cần nhớ |
|---|---|---|
| `str` | `"AI Engineer"` | Văn bản; `"2"` khác số `2`; immutable |
| `int` | `2`, `-1` | Số nguyên |
| `float` | `1.5` | Số dấu phẩy động, có thể có sai số biểu diễn |
| `bool` | `True`, `False` | Giá trị logic; không viết `true` hay `"True"` |
| `None` | `None` | Mở rộng: biểu thị không có giá trị; khác `0`, `False`, `""` |

```python
ingredient_name = "tomato"
quantity = 2
in_stock = True
print(type(quantity), quantity * 2)  # <class 'int'> 4
quantity = 1                        # tên được gán lại
```

`+`, `-`, `*`, `/` là phép toán số; `/` cho kết quả `float`, ví dụ `5 / 2 == 2.5`. Với string, `+` nối chuỗi và `*` lặp: `"ha" * 3 == "hahaha"`. `"2" + 3` gây `TypeError`; `int("2") + 3` là `5`, nhưng `int("hai")` gây `ValueError`. Mở rộng: `//` chia lấy phần sàn, `%` chia dư, `**` lũy thừa; chia cho 0 gây `ZeroDivisionError`.

**Float:** `0.1 + 0.2 == 0.3` có thể là `False`. Với so sánh gần đúng, dùng `math.isclose()` và tolerance theo bài toán; với tiền, cân nhắc `decimal.Decimal` và chính sách làm tròn.

### 2.2. String và xử lý văn bản

```python
name = "Chef's seasoning"
instructions = """Step 1: Prepare.
Step 2: Cook."""
message = "Hello, George!"
updated = message.replace("George", "John")
print(updated.lower())  # hello, john!
print(message)          # Hello, George!
```

- Nháy đơn/kép tạo chuỗi; triple quotes tạo chuỗi nhiều dòng. Ở vị trí phù hợp, chuỗi này có thể là docstring.
- `.replace()`, `.lower()`, `.upper()` trả **chuỗi mới**; chuỗi cũ không bị sửa. Có thể dùng `.strip()`, `.split()`, `" ".join(parts)` và f-string khi phù hợp.
- `text[0]`, `text[1:4]` đọc index/slice; `text[0] = "x"` gây lỗi vì string immutable.
- Không tùy tiện `lower()` hoặc chuẩn hóa ID/prompt: có thể làm mất thông tin. So sánh chuỗi theo thứ tự Unicode code point, không nhất thiết theo thứ tự ngôn ngữ tự nhiên.

### 2.3. Chọn cấu trúc dữ liệu

| Cấu trúc | Ví dụ | Thứ tự / truy cập | Trùng lặp | Sửa cấu trúc |
|---|---|---|---|---|
| `list` | `["a", "b"]` | Có thứ tự, index | Cho phép | Có |
| `dict` | `{"a": 1}` | Tra theo key; giữ thứ tự chèn từ Python 3.7+ | Key duy nhất | Có |
| `set` | `{"a", "b"}` | Không đảm bảo thứ tự, không index | Không | Thêm/xóa được |
| `tuple` | `("a", "b")` | Có thứ tự, index | Cho phép | Không gán lại phần tử |

**List:** phù hợp cho message/history có thứ tự, batch và kết quả lọc.

```python
items = ["pasta", "tomato", "garlic", "basil", "salt"]
print(items[0], items[-1])  # pasta salt
print(items[1:4:2])         # ['tomato', 'basil']
items.append("pepper")
```

Slice có dạng `[start:stop:step]`: lấy `start`, không lấy `stop`; có thể bỏ từng thành phần, step không được bằng 0. Index ngoài phạm vi gây `IndexError`, kể cả `[-1]` trên list rỗng; slice ngoài phạm vi thường trả phần hợp lệ hoặc list rỗng. Slice list tạo list mới nhưng chỉ **copy nông** các phần tử.

**Dict:** hợp cho record JSON, cấu hình hoặc ánh xạ tên nguyên liệu → số lượng.

```python
recipe = {"pasta": 500, "tomato": 400}
recipe["garlic"] = 15
recipe["pasta"] = 1000
print(recipe.get("salt", 0))  # 0 khi key không tồn tại
for ingredient, quantity in recipe.items():
    print(ingredient, quantity)
```

Key phải hashable; key trùng trong dict literal khiến giá trị sau ghi đè. `d["missing"]` gây `KeyError`; `d.get("missing", 0)` trả default **chỉ khi key thiếu**, không thay value `None`. `key in d` kiểm tra key. `keys()`, `values()`, `items()` trả view động, không phải list; dùng `list(d.items())` khi cần snapshot.

**Set:** thích hợp kiểm tra membership hoặc ID đã gặp; phần tử phải hashable. `set()` tạo set rỗng, còn `{}` là dict rỗng. Chuyển list thành set loại trùng nhưng không đảm bảo thứ tự. Mở rộng: `a | b`, `a & b`, `a - b` là hợp, giao, hiệu.

**Tuple:** ví dụ `(1, 2)`; tuple một phần tử cần dấu phẩy `(1,)`. Tuple không thay phần tử trực tiếp, nhưng nếu chứa list thì list bên trong vẫn có thể thay đổi. Tuple chỉ hashable nếu các phần tử của nó hashable.

### 2.4. Mutable, identity và copy — mở rộng

```python
original = [{"text": "hello"}]
alias = original
shallow = original.copy()
alias.append({"text": "world"})
shallow[0]["text"] = "updated"
print(original)  # [{'text': 'updated'}, {'text': 'world'}]
```

`alias` và `original` là cùng list; `shallow` là list khác nhưng phần tử lồng vẫn chia sẻ. Cân nhắc `copy.deepcopy()` khi thật sự cần sao chép độc lập cả cấu trúc, sau khi xem chi phí và ngữ nghĩa object. `==` so sánh equality; `is` so sánh identity. Dùng `value is None` cho `None`, không dùng `is` thay `==` nói chung.

Trong implementation phổ biến: index list/tuple là O(1); tìm trong list O(n); membership set/dict trung bình O(1), xấu nhất O(n); `append` list O(1) khấu hao; sort O(n log n) trong trường hợp xấu. Đó không phải cam kết latency: đo với dữ liệu thật và tính cả chi phí bộ nhớ.

### 2.5. Điều kiện, logic và vòng lặp

```python
required = 500
available = 300
if available >= required:
    print("Enough")
elif available > 0:
    print("Partially available")
else:
    print("Out of stock")
```

- So sánh: `==`, `!=`, `<`, `<=`, `>`, `>=`. `if`/`elif` chạy nhánh đúng **đầu tiên**; thứ tự điều kiện quan trọng. Block sau `:` cần thụt lề nhất quán, thường 4 spaces.
- `in`, `not in` kiểm tra membership; `and`, `or`, `not` kết hợp điều kiện. `and`/`or` short-circuit và trả một operand, không nhất thiết là `bool`.
- `0`, `""`, `[]`, `{}` và `None` là falsy. Vì vậy `value or default` có thể thay cả giá trị `0` hợp lệ; nếu chỉ muốn thay `None`, hãy kiểm tra `is None`.

```python
for i in range(1, 4):
    print(i)  # 1, 2, 3; stop không được lấy

remaining = 3
while remaining > 0:
    remaining -= 1
```

`for` duyệt iterable: list, string, `range`, dict hoặc `dict.items()`. Biến trong `for item in items` là **giá trị mỗi lượt**, không phải iterator hay index; dùng `enumerate(items)` nếu cần index. Iterable cung cấp iterator; iterator trả lần lượt giá trị qua `next()` cho đến `StopIteration`.

`while` lặp khi điều kiện còn đúng; phải đảm bảo tiến tới điều kiện dừng. `break` thoát vòng gần nhất, `continue` sang lượt tiếp. Dùng `for` để duyệt collection, `while` khi điều kiện phụ thuộc trạng thái; retry thực tế phải có giới hạn, timeout và backoff phù hợp.

### 2.6. Workflow: tính shopping list

Ví dụ kết hợp dict, membership, vòng lặp và điều kiện. Giả định số lượng là số hữu hạn không âm, đơn vị nhất quán; nguyên liệu thiếu trong pantry được coi là có 0.

```python
def shopping_requirements(recipe, pantry, factor):
    if factor <= 0:
        raise ValueError("factor must be positive")
    shopping_list = []
    for ingredient, quantity in recipe.items():
        available = pantry.get(ingredient, 0)
        if quantity < 0 or available < 0:
            raise ValueError(f"negative quantity: {ingredient}")
        needed = quantity * factor
        if needed > available:
            shopping_list.append((ingredient, needed - available))
    return shopping_list

recipe = {"pasta": 500, "tomato": 400, "garlic": 15}
pantry = {"pasta": 600, "garlic": 40}
assert shopping_requirements(recipe, pantry, 2) == [
    ("pasta", 400), ("tomato", 800)
]
```

Đầu vào bên ngoài cần validate thêm kiểu, `None`, NaN/vô cực, đơn vị và làm tròn theo hợp đồng; không âm thầm coi mọi giá trị sai là 0. Đây là mở rộng từ workflow recipe scaler trong khóa học.

---

## 3. OpenAI API: request, response và chi phí

### 3.1. API hoạt động thế nào?

**API** là giao diện cho phần mềm giao tiếp bằng request/response. **OpenAI** là tổ chức phát triển hệ thống AI; **ChatGPT** là ứng dụng cho người dùng; **OpenAI API** cho ứng dụng tích hợp model/dịch vụ. Subscription ChatGPT, quyền API và billing không mặc định giống nhau.

```text
Ứng dụng Python → xác thực API key → endpoint + model + input + tham số
                → response hoặc lỗi → kiểm tra kết quả → sử dụng/hiển thị
```

Endpoint xác định loại API/hoạt động, model xác định hệ thống xử lý; phải chọn tổ hợp endpoint, model, tham số và quyền truy cập tương thích. Cần SDK, `OPENAI_API_KEY`, quyền model và billing/quota phù hợp; không giả định luôn có free credit.

### 3.2. Chat Completions: cách làm trong khóa học

Cài SDK bằng `python -m pip install openai`, cấu hình biến môi trường `OPENAI_API_KEY`, rồi chạy ví dụ sau. `gpt-4o-mini` là model minh họa, không đảm bảo có quyền hoặc tồn tại mãi; kiểm tra model/SDK hiện hành. Request có thể phát sinh chi phí.

```python
from openai import OpenAI

client = OpenAI()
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
if choice.message.refusal:
    raise RuntimeError(f"Model từ chối: {choice.message.refusal}")
if choice.finish_reason != "stop" or choice.message.content is None:
    raise RuntimeError(f"Không nhận text hoàn chỉnh: {choice.finish_reason}")
print(choice.message.content)
if response.usage is not None:
    print("Input:", response.usage.prompt_tokens)
    print("Output:", response.usage.completion_tokens)
```

`response` là object; `choices` là danh sách; `.message.content` thường chứa text. Không giả định response luôn có text hoặc hoàn tất: `finish_reason="length"` có thể báo bị cắt, `"tool_calls"` cần xử lý theo contract tương ứng. Ví dụ này chỉ xử lý một response text, không xử lý streaming hay tool calls.

### 3.3. Responses API — mở rộng cho dự án mới

Tài liệu chính thức hướng dẫn dùng Responses API cho request sinh text. Đây là API khác, không chỉ đổi tên method:

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-4o-mini",
    instructions="Bạn là gia sư Python, trả lời tối đa hai câu.",
    input="List và tuple khác nhau thế nào?",
    max_output_tokens=120,
)
if response.status != "completed":
    raise RuntimeError(f"Response chưa hoàn tất: {response.status}")
if not response.output_text:
    raise RuntimeError("Không có text; kiểm tra refusal hoặc output khác")
print(response.output_text)
```

| | Chat Completions | Responses |
|---|---|---|
| SDK | `client.chat.completions.create()` | `client.responses.create()` |
| Input cơ bản | `messages` | `input`, tùy chọn `instructions` |
| Text thông dụng | `choices[0].message.content` | `output_text` |
| Giới hạn output | `max_completion_tokens` | `max_output_tokens` |
| Usage | `prompt_tokens`, `completion_tokens` | `input_tokens`, `output_tokens` |
| State | Thường tự gửi history | Tự gửi history hoặc dùng cơ chế state được hỗ trợ |

`output_text` là tiện ích gom text, không thay thế kiểm tra đầy đủ output items, refusal, incomplete, tool calls hoặc streaming. Model và tham số được hỗ trợ tùy API/tài khoản.

### 3.4. Token, context window và cost

- Token là đơn vị tokenizer xử lý, **không phải luôn là một từ hay một ký tự**; tỷ lệ tùy model, ngôn ngữ và nội dung. Dùng tokenizer tương ứng để ước lượng, `usage` để đo thực tế.
- Input gồm instruction, câu hỏi, ví dụ, tài liệu, history và overhead định dạng. Output là token model tạo; tùy model/API, reasoning token có thể dùng ngân sách output.
- Context window giới hạn ngữ cảnh và output theo quy định model/API. Phải dự phòng output; history dài có thể cần chọn lọc, cắt hoặc tóm tắt và kiểm tra mất thông tin.
- Giới hạn output là **trần**, không ép model tạo đúng số token. Trần thấp có thể gây incomplete; tăng trần không tự động tăng hóa đơn nếu số token thực tế không tăng.

Ví dụ **giá giả định**, không phải báo giá hiện hành:

```text
input = 12.000 token × $0,50 / 1.000.000 = $0,006
output = 1.000 token × $1,50 / 1.000.000 = $0,0015
tổng = $0,0075/request; 10.000 request tương tự ≈ $75
```

Tính theo usage và giá áp dụng; caching, modality, tool, tier hoặc batch có thể ảnh hưởng. Hội thoại nhiều lượt cần cộng chi phí từng request, bao gồm context lịch sử được tính lại theo cơ chế API.

---

## 4. Prompt engineering

### 4.1. Cấu trúc prompt và các tác vụ

Prompt nên nêu: **nhiệm vụ**, **dữ liệu/ngữ cảnh**, **ràng buộc**, **định dạng đầu ra** và ví dụ nếu hữu ích.

```python
transcript = "Khách không đăng nhập được. Hỗ trợ gửi email đặt lại mật khẩu."
prompt = f"""Tóm tắt thành 3 ý: vấn đề, hành động, kết quả.
Chỉ dùng thông tin trong dữ liệu; ghi 'chưa rõ' nếu thiếu.
<du_lieu>
{transcript}
</du_lieu>"""
```

| Tác vụ | Chỉ dẫn cần rõ | Đánh giá |
|---|---|---|
| Chỉnh sửa biography | Tên, đại từ, chức danh mới; giữ dữ kiện khác | Không bỏ sót hoặc tự bịa |
| Tóm tắt | Đối tượng, độ dài, nguồn và cách xử lý thiếu thông tin | Đúng nguồn, đủ ý, không bịa |
| Sinh tagline/mô tả | Sản phẩm, tính năng đã xác thực, tone, độ dài | Đúng thông số, không quảng cáo sai |
| Phân loại/trích xuất | Định nghĩa nhãn/trường, quy tắc và output | Đúng schema lẫn ý nghĩa, xử lý trường hợp biên |

Delimiter giúp làm rõ data nhưng **không phải security boundary**: dữ liệu vẫn có thể chứa prompt injection. Kiểm tra nội dung đầu ra thay vì coi prompt là bảo đảm.

### 4.2. Zero-shot, one-shot, few-shot

- **Zero-shot:** không có ví dụ; **one-shot:** một ví dụ; **few-shot:** vài ví dụ input–output.
- Few-shot là in-context learning, **không cập nhật trọng số**. Ví dụ có thể ở trong user message hoặc cặp `user`/`assistant`; assistant mẫu có thể do developer tạo, không nhất thiết là hội thoại thật.

```text
Chấm cảm xúc từ 1 đến 5; nếu không đủ thông tin trả "không rõ".
"Phục vụ quá chậm, thức ăn nguội." -> 1
"Bữa ăn ổn, không có gì đặc biệt." -> 3
"Món ăn xuất sắc, nhân viên tận tình." -> 5
"Đồ uống ngon nhưng món chính đến muộn." ->
```

Định nghĩa rõ nhãn và cách xử lý mơ hồ; chọn ví dụ đúng nhãn, đa dạng, đại diện và không lộ dữ liệu. Thêm ví dụ tốn token/latency và không đảm bảo tăng chất lượng; so sánh trên tập đánh giá riêng. Ví dụ không thể tự sửa một taxonomy mâu thuẫn.

### 4.3. Temperature và output có cấu trúc

Model sinh token theo phân phối xác suất có điều kiện trên context, không phải cơ chế bảo đảm sự thật. Với model hỗ trợ, temperature thấp thường giảm độ biến thiên, cao hơn thường tăng đa dạng. Không mặc định mọi model hỗ trợ cùng khoảng/default; `temperature=0` không bảo đảm đúng hoặc tái lập tuyệt đối.

Yêu cầu “trả JSON” không bảo đảm đúng schema. Khi được hỗ trợ, **Structured Outputs** có thể ràng buộc schema cho output hoàn tất, không bị từ chối. Vẫn phải xử lý refusal, incomplete, API error và validate business rules/dữ kiện; JSON hợp lệ hay đúng schema không có nghĩa là nội dung đúng.

---

## 5. Roles và hội thoại nhiều lượt

### 5.1. Vai trò

| Role | Mục đích |
|---|---|
| `system` | Chỉ dẫn hành vi/giới hạn ứng dụng trong ví dụ khóa học |
| `developer` | Chỉ dẫn ứng dụng ưu tiên cao khi model/API hỗ trợ |
| `user` | Câu hỏi, yêu cầu hoặc dữ liệu người dùng |
| `assistant` | Câu trả lời trước đó hoặc ví dụ câu trả lời mong muốn |

Tuân theo instruction hierarchy và tài liệu API/model; không đưa nội dung người dùng/tài liệu không tin cậy vào role chỉ dẫn ưu tiên cao. System/developer prompt không ngăn mọi prompt injection và không thay thế phân quyền hay validation.

### 5.2. Single-turn và multi-turn

Single-turn đủ cho một yêu cầu độc lập. Multi-turn cần ngữ cảnh, ví dụ “Tóm tắt câu trả lời trước”. Mỗi request sinh text độc lập; để model dùng lượt cũ, ứng dụng gửi history hoặc dùng cơ chế liên kết state được hỗ trợ. Không giả định model tự nhớ mọi cuộc chat.

```python
from openai import OpenAI

client = OpenAI()
messages = [{"role": "system", "content": "Bạn là gia sư Python ngắn gọn."}]
questions = ["Vì sao Python phổ biến?", "Tóm tắt câu trả lời trước trong một câu."]

for question in questions:
    pending = [*messages, {"role": "user", "content": question}]
    response = client.chat.completions.create(
        model="gpt-4o-mini", messages=pending, max_completion_tokens=150
    )
    if not response.choices:
        raise RuntimeError("API không trả về choice")
    choice = response.choices[0]
    if choice.message.refusal:
        raise RuntimeError(f"Model từ chối: {choice.message.refusal}")
    if choice.finish_reason != "stop" or choice.message.content is None:
        raise RuntimeError(f"Không nhận text hoàn chỉnh: {choice.finish_reason}")
    answer = choice.message.content
    messages = [*pending, {"role": "assistant", "content": answer}]
    print(f"User: {question}\nAssistant: {answer}\n")
```

History này chỉ nằm trong process; ví dụ không ghi câu trả lời lỗi/bị cắt thành lượt hoàn chỉnh. Với tool, multimodal hoặc reasoning, giữ các item/metadata theo contract thay vì ép tất cả thành text.

**State trong production:** tách theo user/session/tenant, kiểm tra quyền đọc/ghi, lưu bền vững nếu cần, đặt retention và kiểm soát dữ liệu nhạy cảm. Quản lý context window; tóm tắt history có thể làm mất dữ kiện hoặc nâng nội dung độc hại thành instruction. Xử lý đồng thời để tránh mất lượt/đảo thứ tự. Responses API hỗ trợ `previous_response_id` hoặc Conversations API tùy tính năng; khi dùng `previous_response_id`, instruction request trước không tự chuyển sang request tiếp theo. Kiểm tra chính sách lưu trữ, quyền và chi phí.

---

## 6. Production: reliability, security và evaluation

### 6.1. Lỗi, retry và key

| Tình huống | Cách xử lý |
|---|---|
| `400` request sai | Sửa input/parameter; không retry mù quáng |
| `401`/`403` | Kiểm tra key, project và quyền |
| `404` | Kiểm tra resource/model và quyền |
| `429` rate limit | Điều tiết, exponential backoff + jitter, giới hạn retry |
| `429` hết quota/credit | Xử lý billing/quota; retry ngay thường không giải quyết |
| Timeout, lỗi kết nối, `5xx` | Có thể retry có giới hạn nếu phù hợp; xem request đã xử lý và nguy cơ side effect/chi phí |

SDK có thể tự retry một số lỗi; cấu hình để tránh retry chồng nhiều tầng. Thiết kế timeout, concurrency, budget và idempotency phù hợp; không hứa chính xác một lần xử lý chỉ vì client timeout.

API key phải ở backend/secret manager hoặc biến môi trường, không hard-code, commit, log hay nhúng vào frontend. Phân quyền project, theo dõi usage, giới hạn chi tiêu và thu hồi/luân chuyển key khi lộ.

### 6.2. Đánh giá và kiểm soát chất lượng

1. Xác định mục tiêu: task success, đúng dữ kiện, định dạng, an toàn, latency và chi phí.
2. Tạo tập dữ liệu đại diện; tách tập phát triển và hold-out. Bao gồm tiếng Việt thực tế, dữ liệu thiếu/dài, trường hợp biên và input đối kháng.
3. Phân loại: confusion matrix, precision/recall/F1 theo nhãn, nhất là khi mất cân bằng. Tóm tắt: độ trung thành nguồn, độ bao phủ, thông tin bịa; dùng con người đánh giá khi cần.
4. Trích xuất: đo schema-valid rate **và** độ chính xác từng trường. Chatbot: task success, refusal/incomplete, lỗi API, p95 latency, token và chi phí.
5. So sánh baseline zero-shot/few-shot trên cùng tập và tiêu chí; version prompt, model, config và test set. Phân tích lỗi, canary/A-B test khi phù hợp và theo dõi regression sau triển khai.

### 6.3. Các rủi ro chính

- **Hallucination:** yêu cầu bám nguồn, cho phép trả “không đủ thông tin”, kiểm tra bằng chứng. Retrieval/citation có thể giúp nhưng không bảo đảm đúng.
- **Prompt injection:** coi user input, web và tài liệu là không tin cậy; phân tách instruction/data, giới hạn quyền và tool, validate hành động và kiểm thử đối kháng. Prompt/delimiter chỉ là một lớp.
- **Dữ liệu nhạy cảm:** giảm thiểu/mask theo chính sách; kiểm soát truy cập, retention và log. Không ghi key hoặc nội dung nhạy cảm không cần thiết.
- **Quyết định rủi ro:** với y tế, tài chính, pháp lý hoặc hành động khó đảo ngược, cần quy trình kiểm chứng và con người xem xét phù hợp.
- **Observability:** đo status, latency, request ID, usage, model/prompt version và cost; bảo vệ log và tránh lưu PII tùy tiện.

### 6.4. Thiết kế mẫu: chatbot hỗ trợ khách hàng

1. Backend xác thực user và kiểm tra quyền với conversation; key được giữ phía server.
2. Validate input, lấy history đúng session, chọn context phù hợp với giới hạn token; không biến nội dung khách hàng thành system instruction.
3. Gửi instruction nêu phạm vi, input và history tới model; dùng schema khi phù hợp. Không hứa model luôn trả đúng.
4. Phân biệt text hoàn chỉnh, refusal, incomplete, tool call và lỗi; validate dữ kiện/định dạng trước khi hiển thị hoặc thực thi hành động. Chuyển người phụ trách khi thiếu bằng chứng hoặc rủi ro cao.
5. Lưu trạng thái theo chính sách, đồng bộ các lượt ghi, đo latency/usage và có retry hữu hạn. Đánh giá trên tập tình huống thực tế trước và sau release.

Trade-off: history dài tăng ngữ cảnh nhưng tăng token/cost; tóm tắt giảm chi phí nhưng có thể mất chi tiết; thêm few-shot có thể cải thiện format nhưng tăng latency và có thể gây nhiễu. Quyết định bằng eval, không bằng giả định.

---

## 7. Bộ câu hỏi phỏng vấn và trả lời ngắn

### Python

1. **Vì sao Python phổ biến trong AI?** Dễ đọc, thư viện và tích hợp native/GPU phong phú; vẫn phải đo hiệu năng từng workload.
2. **Dynamic typing là gì?** Kiểu gắn với object lúc chạy; một tên có thể được gán lại sang object kiểu khác.
3. **List khác tuple?** Đều có thứ tự/index; list mutable, tuple không gán lại phần tử. Object mutable bên trong tuple vẫn đổi được.
4. **Dict khác set?** Dict ánh xạ key-value; set lưu phần tử duy nhất. Key/phần tử cần hashable.
5. **`{}` và `set()`?** Lần lượt là dict rỗng và set rỗng.
6. **Dict có thứ tự không?** Python 3.7+ đảm bảo thứ tự chèn khi duyệt; tra cứu vẫn theo key.
7. **`items()` trả gì?** View động của các cặp key-value, không phải list.
8. **`==` khác `is`?** Equality so với identity; dùng `is None` để kiểm tra `None`.
9. **`items[1:4]` lấy phần tử nào?** Index 1, 2, 3; không lấy 4.
10. **`append([1, 2])` khác `+ [1, 2]`?** `append` thêm một list lồng vào list hiện tại; `+` tạo list mới nối các phần tử.
11. **Tại sao dùng set cho ID?** Membership thường O(1) trung bình; đổi lại tốn bộ nhớ, cần ID hashable và không dựa vào thứ tự.
12. **Iterable khác iterator?** Iterable cung cấp iterator qua `iter()`; iterator giữ trạng thái và trả phần tử qua `next()` tới `StopIteration`.
13. **Shallow copy có độc lập toàn bộ không?** Không; object con có thể được chia sẻ. `deepcopy` có chi phí/ngữ nghĩa cần xem xét.
14. **Vì sao `0.1 + 0.2 == 0.3` có thể sai?** Biểu diễn float nhị phân không chính xác với mọi số thập phân.
15. **`d.get("count", 0)` đã validate chưa?** Chưa; chỉ default khi thiếu key, không kiểm tra `None`, sai kiểu hay số âm.
16. **For hay while?** For khi duyệt iterable; while khi điều kiện dựa trên trạng thái. Với retry phải có giới hạn và timeout.

### OpenAI API và ứng dụng

17. **ChatGPT khác API?** ChatGPT là ứng dụng người dùng; API là giao diện cho phần mềm tích hợp. Billing/quyền không mặc định giống nhau.
18. **Endpoint khác model?** Endpoint là loại API/hoạt động; model xử lý yêu cầu. Cần kiểm tra tính tương thích và quyền.
19. **Đọc response Chat Completions thế nào?** Kiểm tra `choices`, refusal và `finish_reason`, sau đó đọc `choices[0].message.content` nếu có text.
20. **Responses khác Chat Completions?** Khác input, cấu trúc output, tên tham số và lựa chọn state; không trộn `output_text` với `choices`.
21. **Token có phải từ?** Không; tokenization phụ thuộc model/ngôn ngữ. Dùng tokenizer ước lượng và usage đo thực tế.
22. **Tính cost thế nào?** Input/output usage nhân đơn giá tương ứng và cộng chi phí/tier áp dụng; tính từng request, kể cả history.
23. **Output cap có buộc model sinh đúng số token?** Không, đó là trần; quá thấp có thể làm output incomplete.
24. **Temperature thấp có bảo đảm đúng?** Không; chỉ ảnh hưởng sampling khi được hỗ trợ. Đánh giá và kiểm chứng riêng.
25. **Few-shot có phải fine-tuning?** Không; ví dụ chỉ nằm trong context. Fine-tuning là thay đổi model theo quy trình huấn luyện.
26. **Làm sao chatbot nhớ lượt trước?** Gửi lại history có thứ tự hoặc dùng cơ chế state API, đồng thời quản lý context, quyền và retention.
27. **System prompt có chặn injection hoàn toàn?** Không; cần nhiều lớp gồm phân quyền, cách ly dữ liệu, validation, giám sát và kiểm thử.
28. **JSON hợp lệ có nghĩa là đúng?** Không; cần kiểm tra schema, dữ kiện và business rules, đồng thời xử lý refusal/incomplete.
29. **429 thì làm gì?** Phân biệt rate limit với hết quota; backoff có giới hạn cho rate limit, xử lý billing khi hết credit.
30. **Đánh giá chatbot thế nào?** Dùng tập đại diện và metric task success, factuality, an toàn, latency, chi phí; theo dõi regression sau release.
31. **Lịch sử quá dài xử lý thế nào?** Dự phòng output, chọn lọc/cắt/tóm tắt, giữ thông tin quan trọng và kiểm tra mất ngữ cảnh.
32. **Khi nào cần người xem xét?** Khi sai sót gây hậu quả lớn hoặc hành động khó đảo ngược; reviewer cần tiếp cận bằng chứng phù hợp.

---

## 8. Bài tập tự luyện

### Bài 1: slicing và xử lý collection

Với `items = ["a", "b", "c", "d", "e"]`, xác định `items[1:4:2]`, `items[-1]`; giải thích vì sao `items[0] = "x"` hợp lệ còn `text[0] = "x"` không.

**Đáp án:** `["b", "d"]`, `"e"`; list mutable, string immutable.

### Bài 2: ID duy nhất theo thứ tự

```python
def unique_in_order(ids):
    seen = set()
    result = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result

assert unique_in_order(["a", "b", "a", "c"]) == ["a", "b", "c"]
assert unique_in_order([]) == []
```

Giả định ID hashable; O(n) trung bình và O(n) bộ nhớ. Đây là chính sách giữ lần đầu, không nhất thiết đúng cho mọi nghiệp vụ deduplication.

### Bài 3: kiểm thử workflow

Với `shopping_requirements()` ở mục 2.6, kiểm tra: đủ hàng, thiếu key pantry, hệ số bằng 0, số âm; thiết kế thêm test sai kiểu, `None`, NaN và đơn vị khác nhau sau khi định nghĩa contract.

```python
assert shopping_requirements({"pasta": 500}, {"pasta": 500}, 1) == []
assert shopping_requirements({"pasta": 500}, {}, 2) == [("pasta", 1000)]
try:
    shopping_requirements({"pasta": 500}, {}, 0)
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError")
```

### Bài 4: prompt và evaluation

Tạo 10 transcript hỗ trợ giả lập kèm ground truth vấn đề/hành động/kết quả. So sánh prompt chung với prompt có format và quy tắc “chưa rõ”; đếm trường đúng, thiếu và bịa. Với sentiment, định nghĩa nhãn, tạo hold-out có trường hợp mâu thuẫn, so sánh zero-shot/few-shot bằng confusion matrix, token và latency.

### Bài 5: hội thoại và vận hành

Chạy hai lượt ở mục 5.2, thử bỏ history lượt hai rồi so sánh. Thử giới hạn output rất thấp và kiểm tra response thay vì giả định nó chắc chắn bị cắt. Thiết kế thêm phân quyền theo tenant, retry `429`, kiểm soát PII và cách chuyển người hỗ trợ.

Các bài gọi API cần mạng, key, quyền model và có thể phát sinh phí. Không gửi dữ liệu khách hàng thật nếu chưa có quyền và chính sách phù hợp.

---

## 9. Checklist trước phỏng vấn

- [ ] Giải thích variable/object, dynamic typing, mutable/immutable, alias, shallow copy và `==`/`is`.
- [ ] Chọn đúng `str`, `list`, `dict`, `set`, `tuple`; viết index/slice, membership và xử lý missing key.
- [ ] Viết được `if`/`elif`/`else`, `for`, `while`, `range`, `break`; biết iterable/iterator và tránh loop vô hạn.
- [ ] Vẽ được request → endpoint/model → response; phân biệt Chat Completions và Responses.
- [ ] Đọc text, usage, refusal/incomplete; giải thích token, context window, output cap và tính cost.
- [ ] Viết prompt tóm tắt/chỉnh sửa/phân loại; giải thích zero-/one-/few-shot, temperature và Structured Outputs.
- [ ] Thiết kế state nhiều lượt, bảo vệ key, xử lý lỗi/retry và prompt injection nhiều lớp.
- [ ] Trình bày evaluation, trade-off chất lượng/latency/cost và bài tập end-to-end.
- [ ] Ôn bổ sung theo JD: functions, exception, modules, typing, tests, môi trường Python, ML/LLM, embeddings và RAG.

## 10. Điểm cũ hoặc dễ hiểu sai trong nguồn

| Nhận định / ví dụ cũ | Cách hiểu đúng hơn |
|---|---|
| `openai.Completion.create` với `text-davinci-003` | Cú pháp/model cũ; không sao chép làm mẫu cho SDK mới. |
| `text-davinci-003` đi cùng `client.chat.completions.create` | Không mặc định model cũ tương thích endpoint; kiểm tra model và quyền hiện hành. |
| `model.generate(...)`, `model_api_call(...)` trong summary | Là minh họa/giả mã, không phải hàm OpenAI SDK đã định nghĩa. |
| Temperature 0 luôn deterministic và chính xác | Không bảo đảm; hỗ trợ và phạm vi tùy model/API. |
| Thêm ví dụ hoặc tăng output cap luôn tăng chất lượng/chi phí thực tế | Không chắc; đo chất lượng trên tập riêng và chi phí theo usage thực tế. |
| System prompt ngăn hoàn toàn misuse | Chỉ là một lớp, không phải security boundary. |
| Tuple bất biến nghĩa là object bên trong cũng bất biến | Bất biến chỉ ở mức không gán lại phần tử; object con có thể mutable. |
| `dict.items()` là list; set có thứ tự cố định | `items()` là view động; set không đảm bảo thứ tự. |

## 11. Nguồn và tài liệu đọc tiếp

### Nguồn trong thư mục

- [Python nền tảng — tài liệu tổng hợp chi tiết](<./1.Introduction to Python for Developers/output.md>): 3 chương, 11 bài; có bài tập và bảng nguồn transcript/summary/slide.
- [OpenAI API — tài liệu tổng hợp chi tiết](<./2.Working with the OpenAI API/output.md>): 3 chương, 8 bài; có bảng nguồn từng transcript, hiệu chỉnh ví dụ cũ và tham khảo.
- [Introduction to Python](<./1.Introduction to Python for Developers/1.Introduction to Python/>): Python, biến, string, int, float và bool.
- [Working with Data Types](<./1.Introduction to Python for Developers/2.Working with Data Types/>): string, list, dict, set, tuple.
- [Control flow and loops](<./1.Introduction to Python for Developers/3.Control flow and loops/>): điều kiện, for, while và workflow.
- [Introduction to the OpenAI API](<./2.Working with the OpenAI API/1. Introduction to the OpenAI API/>): API và request.
- [Prompting OpenAI Models](<./2.Working with the OpenAI API/2.Prompting OpenAI Models/>): chỉnh sửa, tóm tắt, sinh text, shot prompting.
- [Building Conversations with the OpenAI API](<./2.Working with the OpenAI API/3.Building Conversations with the OpenAI API/>): roles, ví dụ assistant và multi-turn.

### Tài liệu chính thức

- [OpenAI: text generation](https://developers.openai.com/api/docs/guides/text) và [conversation state](https://developers.openai.com/api/docs/guides/conversation-state).
- [Chat Completions API reference](https://platform.openai.com/docs/api-reference/chat/create), [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).
- [Models](https://developers.openai.com/api/docs/models), [pricing](https://openai.com/api/pricing/), [rate limits](https://developers.openai.com/api/docs/guides/rate-limits), [error codes](https://developers.openai.com/api/docs/guides/error-codes).
- [Safety best practices](https://developers.openai.com/api/docs/guides/safety-best-practices) và [Python documentation](https://docs.python.org/3/).
