# The Essentials of LangChain Agents — Ôn phỏng vấn AI Engineer

## 1. Phạm vi và bản đồ kiến thức

Tài liệu tổng hợp ba bài trong thư mục, tập trung vào **agent, ReAct, custom tool và hội thoại nhiều lượt**. Ví dụ triển khai, lưu ý production và câu hỏi phỏng vấn được bổ sung để làm rõ kiến thức; không phải tất cả đều xuất hiện trong khóa học.

| Bài | Nguồn | Nội dung chính |
|---|---|---|
| Agents in LangChain | [Summary](<1.Agents in LangChain/Summary.txt>), [Transcript](<1.Agents in LangChain/Transcript.txt>), [slide](<1.Agents in LangChain/chapter1.pdf>) | Agent, tool, ReAct, LangGraph, gọi agent |
| Building custom tools | [Summary](<2.Building custom tools/Summary.txt>), [Transcript](<2.Building custom tools/Transcript.txt>), [slide](<2.Building custom tools/chapter1 (1).pdf>) | `@tool`, tính diện tích, truyền tool cho agent |
| Conversation with a ReAct agent | [Summary](<3.Conversation with a ReAct agent/Summary.txt>), [Transcript](<3.Conversation with a ReAct agent/Transcript.txt>), [slide](<3.Conversation with a ReAct agent/chapter1.pdf>) | `messages`, lịch sử, câu hỏi tiếp theo, hiển thị kết quả |

Ba PDF có cùng nội dung nhị phân, là bộ slide 39 trang của chương. Một số slide chứa hình nên được đối chiếu thêm với transcript. Phạm vi không bao gồm các chương LangGraph tiếp theo.

### Câu trả lời 30 giây

> Agent là hệ thống dùng model để quyết định bước tiếp theo và có thể gọi tool nhằm đạt mục tiêu, trong giới hạn do ứng dụng thiết lập. Với ReAct, agent lặp giữa chọn hành động, nhận kết quả và quyết định tiếp tục hay trả lời. Tool có tên, mô tả, schema đầu vào và logic thực thi; model đề xuất lời gọi, còn ứng dụng/runtime thực thi và đưa kết quả trở lại. Muốn hỏi tiếp theo ngữ cảnh, phải truyền hoặc khôi phục đúng lịch sử; không nên nhầm việc in lịch sử với việc lưu trạng thái. Khi production cần kiểm soát quyền, xử lý lỗi, giới hạn vòng lặp và đánh giá cả đường đi lẫn kết quả.

```text
User -> messages -> Model/agent
                      |  chọn tool + đối số
                      v
                   Tool runtime -> kết quả/observation
                      |                   |
                      +----> Model <------+
                               |
                         trả lời hoặc lặp
```

## 2. Agent, tool và workflow

### 2.1. Các thành phần

- **LLM/model**: xử lý ngôn ngữ, tạo câu trả lời hoặc đề xuất tool call và đối số. Model có thể chọn sai tool, thiếu tham số hoặc diễn giải sai kết quả.
- **Tool**: giao diện cho một chức năng bên ngoài model: hàm tính toán, tra cơ sở dữ liệu, gọi API, tìm kiếm hoặc truy xuất tài liệu. Công cụ có thể chỉ đọc hoặc gây tác động như ghi dữ liệu.
- **Agent/runtime**: điều phối các lượt model và tool, chuyển kết quả về model và dừng theo điều kiện. Agent có quyền tự quyết trong phạm vi ứng dụng cho phép, không mặc nhiên có toàn quyền hay tự chủ hoàn toàn.
- **Prompt/instructions và state**: định hướng hành vi và cung cấp ngữ cảnh, bao gồm các message của phiên làm việc.
- **API**: giao diện liên lạc với dịch vụ bên ngoài; một tool có thể bọc API, nhưng không phải tool nào cũng cần API.

Ví dụ trong bài: nhân viên hỏi diện tích căn hộ hình chữ nhật; agent trích xuất kích thước, chọn tool nhân hai cạnh, nhận kết quả và trả lời. Tool giúp thực hiện phép tính xác định thay vì chỉ dựa vào khả năng tính nhẩm của model, **nhưng không bảo đảm toàn hệ thống đúng**: trích xuất sai số, đơn vị sai hoặc chọn sai tool vẫn có thể làm kết quả sai.

### 2.2. Agent khác chain/workflow cố định thế nào?

| Khía cạnh | Chain/workflow cố định | Agent dùng tool |
|---|---|---|
| Đường đi | Các bước chủ yếu do lập trình viên xác định | Model có thể chọn hành động và số lượt trong giới hạn cấu hình |
| Phù hợp | Quy trình ổn định, dễ đặc tả; cần kết quả/chi phí dễ dự đoán | Tác vụ cần chọn công cụ hoặc thích ứng theo kết quả trung gian |
| Đổi lại | Ít linh hoạt khi đường đi thay đổi | Linh hoạt hơn nhưng khó kiểm thử, có thêm độ trễ, chi phí và rủi ro |

Đây là sự khác nhau về **mức độ quyết định** chứ không phải hai loại loại trừ nhau: một workflow có thể chứa một agent, và một agent có thể gọi một tool được triển khai bằng workflow. Với phép nhân hai số đã biết, gọi hàm trực tiếp thường đơn giản hơn agent.

### 2.3. LangChain và LangGraph

- **LangChain** cung cấp các abstraction và integration như model, message và tool để xây dựng ứng dụng LLM.
- **LangGraph** hỗ trợ mô hình hóa quy trình có trạng thái bằng **graph**: **node** là một bước xử lý, **edge** xác định chuyển tiếp; conditional edge có thể chọn đường đi theo state. Graph có thể có vòng lặp.
- Ví dụ slide: node truy vấn database nối với node trả document. ReAct agent cũng có thể được biểu diễn bằng graph model ↔ tool.
- Graph cho phép thiết kế điều khiển, lưu/khôi phục state và các cơ chế khác tùy cấu hình; chỉ dùng graph không tự động bảo đảm độ đúng hay persistence.

## 3. ReAct: Reasoning + Acting

ReAct là cách xen kẽ suy luận/ra quyết định và hành động dựa trên kết quả quan sát được. Ví dụ **mang tính minh họa**, không giả định model sẽ luôn xuất reasoning dạng văn bản:

1. Nhận yêu cầu: “Diện tích hình chữ nhật cạnh 5 và 7 là bao nhiêu?”
2. Model quyết định cần tính diện tích và đề xuất gọi `rectangle_area` với `a=5`, `b=7`.
3. Runtime kiểm tra/gọi tool; tool trả `35`.
4. Model nhận observation, có thể gọi tool tiếp hoặc trả lời “35 đơn vị vuông”.

**Phân biệt quan trọng:** tool-call message là yêu cầu có cấu trúc do model tạo; nó không phải kết quả thực thi. Kết quả tool là message riêng do runtime đưa vào luồng. Không giả định nội dung suy luận nội bộ luôn được công khai hoặc cần được lưu để hệ thống hoạt động.

Một vòng lặp có thể hỏng do gọi tool sai, tham số sai, lỗi dịch vụ, model bỏ qua observation hoặc không dừng. Cần có giới hạn bước/thời gian/chi phí, chính sách xử lý lỗi và kiểm thử. Dừng do đạt giới hạn phải được báo rõ, không trình bày như đã hoàn thành.

## 4. Custom tool: từ hàm Python đến lời gọi có cấu trúc

### 4.1. Hợp đồng của tool

`@tool` biến một hàm thành tool LangChain. Tên, docstring, type hints/schema giúp model biết **khi nào dùng**, **cần đối số nào** và giúp runtime xác thực cấu trúc đầu vào. Mô tả nên ngắn, rõ, nêu đơn vị và ràng buộc; schema hợp lệ không đảm bảo giá trị được trích xuất là đúng với ý người dùng.

Trong slide, `rectangle_area(input: str)` nhận chuỗi hai số phân tách bằng dấu phẩy, sau đó `split`, `strip`, `float` và nhân. Cách này minh họa parsing nhưng dễ lỗi nếu thiếu dấu phẩy hoặc sai định dạng. Hai tham số số riêng thường rõ hơn:

```python
import math
from langchain_core.tools import tool


@tool
def rectangle_area(a: float, b: float) -> float:
    """Calculate rectangle area from two positive side lengths in the same unit."""
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0:
        raise ValueError("Both side lengths must be finite and greater than zero.")
    area = a * b
    if not math.isfinite(area):
        raise ValueError("The calculated area is not finite.")
    return area


# Kiểm tra logic tool độc lập, không cần model hay API key.
assert rectangle_area.invoke({"a": 5, "b": 7}) == 35.0
assert rectangle_area.invoke({"a": 14, "b": 4}) == 56.0
```

- Công thức: `S = a × b`; nếu cả hai cạnh tính bằng mét thì diện tích là mét vuông; cạnh tính bằng feet thì diện tích là square feet. Không thể kết luận là square feet nếu đầu vào không có đơn vị.
- Tool trên giả định hai cạnh **cùng đơn vị**; schema chỉ nhận số, không kiểm tra hay chuyển đổi đơn vị. Ứng dụng phải hỏi lại hoặc chuẩn hóa đơn vị trước khi tính nếu người dùng đưa đơn vị khác nhau.
- `float` đủ cho ví dụ nhưng có sai số biểu diễn; không dùng như giải pháp mặc định cho tính toán tài chính cần độ chính xác thập phân.
- Validation của schema và kiểm tra điều kiện nghiệp vụ là hai việc khác nhau. Lỗi đầu vào nên được thông báo; cách lỗi tool được đưa về model hay làm dừng lời gọi phụ thuộc cấu hình/phiên bản runtime.

### 4.2. Từ ngôn ngữ tự nhiên đến tool

Trong ví dụ dùng model hỗ trợ tool calling:

```text
“Hình chữ nhật 5 m × 7 m” -> model đề xuất {a: 5, b: 7}
-> runtime gọi rectangle_area -> 35.0 -> model diễn đạt “35 m²”
```

Việc ánh xạ ngôn ngữ sang đối số là dự đoán của model, **không phải parser xác định luôn đúng**. Hãy hỏi lại nếu yêu cầu thiếu kích thước hoặc đơn vị quan trọng; với ứng dụng quan trọng, kiểm tra đầu vào và quyền ở phía thực thi, không chỉ dựa vào prompt.

### 4.3. Tool có sẵn hay custom?

Tool có sẵn giúp tích hợp nhanh các dịch vụ như truy vấn database, tìm kiếm hoặc xử lý dữ liệu. Custom tool phù hợp nghiệp vụ riêng, kiểm soát hợp đồng hoặc bọc API nội bộ. Trong cả hai trường hợp, cần xem quyền truy cập, dữ liệu gửi ra ngoài, lỗi, timeout và tác động phụ; tool “có sẵn” không mặc nhiên an toàn.

## 5. Tạo và gọi ReAct agent

Slide sử dụng `langgraph.prebuilt.create_react_agent`. Ví dụ sau giữ cùng hướng tiếp cận với bài, dùng tool ở mục 4:

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

# Đặt OPENAI_API_KEY trong môi trường; không đưa key vào mã nguồn.
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = create_react_agent(model=model, tools=[rectangle_area])

query = "What is the area of a rectangle with sides 5 m and 7 m?"
response = agent.invoke({"messages": [("human", query)]})
print({"user_input": query, "agent_output": response["messages"][-1].content})
```

`response["messages"]` là danh sách message của lượt chạy; message cuối thường là câu trả lời của assistant sau khi agent hoàn tất. Phép lấy `[-1].content` thuận tiện để demo nhưng production cần kiểm tra loại/nội dung message, lỗi và trường hợp chạy chưa hoàn tất. Nội dung message không nhất thiết luôn là chuỗi thuần.

**Thiết lập/phiên bản:** ví dụ cần các package tương thích `langchain-core`, `langchain-openai`, `langgraph`, quyền truy cập model và `OPENAI_API_KEY`. API LangChain/LangGraph thay đổi theo phiên bản; `create_react_agent` là API trong tài liệu khóa học, có thể bị đánh dấu deprecated ở các bản mới. Với dự án mới, kiểm tra [tài liệu agents của LangChain](https://docs.langchain.com/oss/python/langchain/agents) và [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview), lựa chọn API hiện hành như `langchain.agents.create_agent` khi phù hợp và khóa phiên bản dependency. Không giả định hai API có mọi tùy chọn giống nhau. Các đoạn code trong tài liệu này là ví dụ minh họa, không phải kết quả chạy đã được xác nhận trong môi trường hiện tại.

`temperature=0` không bảo đảm model luôn gọi tool, hay kết quả hoàn toàn xác định. Nếu nghiệp vụ bắt buộc tính toán bằng tool, cần thiết kế và kiểm tra cơ chế ép/kiểm chứng phù hợp model và runtime; chỉ đưa tool vào danh sách là chưa đủ.

## 6. Hội thoại nhiều lượt và message history

### 6.1. Các loại message cần phân biệt

| Loại | Ý nghĩa |
|---|---|
| `HumanMessage` | Nội dung người dùng đưa vào |
| `AIMessage` | Đầu ra model; có thể là trả lời, yêu cầu gọi tool, hoặc nội dung và metadata khác |
| `ToolMessage` | Kết quả thực thi tool gắn với một tool call |
| `SystemMessage` | Chỉ dẫn cấp hệ thống khi được ứng dụng cấu hình |

Lọc chỉ `HumanMessage` và `AIMessage` có nội dung có thể hữu ích cho **hiển thị**, nhưng không đồng nghĩa với lưu lại state đầy đủ để chạy tiếp: có thể làm mất tool call, kết quả tool, metadata hoặc system instruction. Các message có thể chứa content dạng block, không chỉ chuỗi; không gọi `.strip()` vô điều kiện.

### 6.2. Truyền history thủ công

Đoạn sau tiếp tục từ `agent` ở mục 5. Không cần checkpointer: ứng dụng tự giữ và truyền lại **toàn bộ** danh sách message từ kết quả trước.

```python
first_query = "What is the area of a rectangle with sides 14 m and 4 m?"
first = agent.invoke({"messages": [("human", first_query)]})
print({"user_input": first_query, "agent_output": first["messages"][-1].content})

# Giữ nguyên message objects, kể cả tool calls và tool results.
history = first["messages"]
follow_up = "What about one with sides 12 m and 14 m?"
second = agent.invoke({"messages": history + [("human", follow_up)]})
print({"user_input": follow_up, "agent_output": second["messages"][-1].content})

# Cho lượt tiếp theo, thay history bằng state mới thay vì nối lại toàn bộ response.
history = second["messages"]
```

Kết quả số kỳ vọng nếu model gọi đúng tool: lượt đầu `56 m²`, lượt sau `168 m²`. Cụm “What about one…” cần ngữ cảnh để hiểu đây vẫn là diện tích hình chữ nhật. Một ví dụ khác trong slide là `4 × 3 = 12`.

Không truyền lại history thì một lần `invoke` độc lập thường không biết lượt trước, trừ khi ứng dụng đã thiết lập cơ chế quản lý state khác. Tránh vừa truyền toàn bộ history thủ công **vừa** dùng cơ chế khôi phục tự động mà không hiểu cách merge: dễ lặp message. Việc in query và output giúp quan sát, nhưng không chứng minh tính đúng; cần kiểm tra kết quả và tool trace.

### 6.3. Từ demo sang production

- Có thể dùng checkpointer/store và định danh phiên theo API/version thực tế để khôi phục hội thoại giữa các lượt; cần cấu hình backend bền vững nếu yêu cầu sống qua restart. Checkpointer trong bộ nhớ không mặc nhiên bền vững.
- Tách session theo người dùng/tenant, xác thực quyền đọc state; quản lý thời hạn lưu, xóa dữ liệu và PII. Không dùng thread ID do client cung cấp làm bằng chứng phân quyền.
- History dài làm tăng token, latency, chi phí và nguy cơ vượt context window. Có thể cắt/tóm tắt có kiểm soát; vẫn giữ thông tin cần thiết và cấu trúc tool-call/tool-result hợp lệ. Tóm tắt có thể mất thông tin.
- Nếu có tool ghi dữ liệu, xem xét idempotency và trạng thái tác vụ khi retry/khôi phục để tránh thực hiện tác động hai lần.

## 7. Lỗi và điểm dễ hiểu nhầm trong nguồn

1. **Snippet tạo agent ở Summary bài 1 không khớp slide**: `tool_module`, `tool=...`, `agent.invoke("human", ...)` và `response.content` không nên được coi là ví dụ chạy chuẩn. Slide dùng danh sách `tools`, `invoke({"messages": [...]})` và đọc `response["messages"][-1].content`; tự định nghĩa hoặc nhập tool thật thay vì giả định có sẵn `tool_module.math`.
2. **Summary bài 2 tách bằng khoảng trắng**, còn slide tách bằng dấu phẩy. Cả hai chỉ hoạt động với định dạng đầu vào tương ứng; không tự xử lý mọi câu tự nhiên. Dùng schema có hai đối số như mục 4 để giảm phụ thuộc vào định dạng chuỗi.
3. **Summary bài 3** ghi đường import và input `{"history": ..., "query": ...}` không khớp ví dụ slide. Với graph trong slide, import từ `langchain_core.messages` và truyền state qua `{"messages": history + [...]}`. Một graph tự thiết kế có thể dùng schema khác, nhưng không được giả định nó là schema của ví dụ này.
4. Slide minh họa output có thể lặp lại lượt mới nhất khi in history và kết quả cuối. Không nên coi việc lặp này là yêu cầu hay dấu hiệu state đúng; render có chủ đích và tránh thêm cùng message hai lần.
5. Transcript nói kiểm tra hội thoại bằng cách in ra. Điều đó chỉ là **quan sát thủ công**, không thay thế unit test, kiểm thử end-to-end hay đánh giá chất lượng.
6. Bài đề cập ví dụ tính square footage nhưng hai số không gắn đơn vị không đủ chứng minh kết quả là feet vuông. Hỏi rõ đơn vị hoặc trả đơn vị vuông chung.

## 8. Thiết kế, an toàn và đánh giá agent

Phần này mở rộng phục vụ phỏng vấn, không phải yêu cầu mà bài giảng đã triển khai đầy đủ.

### 8.1. Các rủi ro và kiểm soát

| Rủi ro | Kiểm soát thiết kế |
|---|---|
| Chọn sai tool/đối số, ảo giác kết quả | Schema và mô tả rõ; kiểm thử trace; kiểm tra kết quả và điều kiện nghiệp vụ; hỏi lại khi thiếu dữ kiện |
| Tool lỗi, chậm hoặc lặp vô hạn | Timeout, giới hạn bước/chi phí, xử lý lỗi rõ ràng; retry có giới hạn cho lỗi tạm thời và chỉ khi an toàn |
| Tool output chứa chỉ dẫn độc hại | Xem nội dung ngoài là dữ liệu không đáng tin; không cho nội dung đó tự thay đổi quyền, policy hay ủy quyền; kiểm soát ở runtime |
| Ghi/xóa/gửi dữ liệu ngoài ý muốn | Least privilege, allowlist, xác thực và kiểm tra phía server; phê duyệt của con người cho hành động nhạy cảm |
| Rò rỉ dữ liệu hoặc secret | Quản lý secret qua môi trường/secret manager; giới hạn dữ liệu đưa vào model và log; kiểm soát quyền và thời gian lưu |
| API side effect bị gọi lại | Idempotency key hoặc cơ chế chống trùng phù hợp; phân biệt lỗi trước/sau khi hệ thống đích đã nhận lệnh |

Prompt không phải ranh giới bảo mật. Kết quả search, nội dung web, tài liệu RAG và output tool có thể chứa prompt injection; không nên giao quyền cao chỉ vì model yêu cầu.

### 8.2. Đánh giá theo tầng

- **Unit test tool:** phép nhân bình thường, số không/âm, NaN/vô cực, input thiếu/sai kiểu; kiểm tra chính sách đơn vị và lỗi.
- **Test agent với model/tool mock:** đúng tool, đúng đối số, đưa observation về model, dừng khi lỗi hoặc chạm giới hạn; không cần phụ thuộc dịch vụ ngoài cho mọi test.
- **Test end-to-end trên tập dữ liệu đại diện:** câu hỏi đủ/thiếu thông tin, nhiều đơn vị, câu hỏi tiếp nối, tool timeout/lỗi, trường hợp không cần tool và nội dung độc hại trong tool output.
- **Đo riêng** task success/correctness, tỷ lệ chọn đúng tool và đối số, tỷ lệ hoàn tất, lỗi, số lượt gọi, token, latency, chi phí và các vi phạm an toàn. Xác định mẫu, tiêu chí chấm và ngưỡng theo bài toán; tool được gọi không chứng minh câu trả lời đúng.
- **Quan sát:** trace theo request/session với tên tool, thời điểm, trạng thái và lỗi phù hợp; hạn chế hoặc che dữ liệu nhạy cảm. Cần phân biệt kết quả tool thực tế với lời khẳng định của model.

## 9. Câu hỏi phỏng vấn thường gặp

**1. Agent khác LLM thông thường thế nào?**  
LLM sinh nội dung hoặc đề xuất hành động; agent dùng model trong vòng điều phối có state và có thể chọn/gọi tool rồi phản ứng với kết quả. Khả năng này phụ thuộc runtime và quyền được cấp.

**2. ReAct là gì?**  
Là cách xen kẽ reasoning/ra quyết định với action và observation. Ví dụ: chọn công cụ tính → nhận số → quyết định bước tiếp hoặc trả lời. Không cần giả định reasoning nội bộ được hiển thị.

**3. Vì sao không giao toàn bộ phép tính cho LLM?**  
Tool tính toán giúp thực hiện phép tính theo logic xác định và kiểm thử độc lập. Tuy nhiên model vẫn có thể lấy sai đầu vào hoặc diễn đạt sai kết quả; phải kiểm tra toàn pipeline.

**4. Điều gì giúp model gọi đúng custom tool?**  
Tên, mô tả, schema và ví dụ rõ ràng, cùng bộ tool đủ phân biệt; kiểm tra trên dữ liệu đại diện. Không có mô tả nào bảo đảm chọn đúng 100%.

**5. Tool call và tool result khác nhau ra sao?**  
Tool call là đề xuất hành động/đối số từ model. Runtime thực thi tool và tạo result/observation. Không được coi đề xuất là bằng chứng hành động đã thành công.

**6. Làm sao agent hiểu câu hỏi tiếp theo?**  
Truyền message history cần thiết cho lần gọi sau, hoặc cấu hình cơ chế state/checkpoint tương ứng. In hội thoại không tự tạo memory; cần quản lý session và quyền truy cập.

**7. Có nên chỉ lưu `HumanMessage` và `AIMessage` để tiếp tục hội thoại?**  
Không mặc định. Đó có thể là một view để hiển thị, nhưng replay có thể cần đầy đủ tool calls, tool results, system message và metadata theo giao thức model/runtime.

**8. LangGraph node và edge là gì?**  
Node là bước xử lý state; edge mô tả chuyển tiếp, có thể có điều kiện. Graph hỗ trợ biểu diễn nhánh và vòng lặp; persistence và kiểm soát dừng phải được cấu hình phù hợp.

**9. Khi nào không nên dùng agent?**  
Khi các bước đã rõ, deterministic workflow hoặc gọi hàm trực tiếp đáp ứng yêu cầu với chi phí, độ trễ và độ phức tạp thấp hơn. Chỉ thêm agent khi khả năng lựa chọn động mang lại giá trị đo được.

**10. Nếu tool gọi API thanh toán thì cần gì?**  
Kiểm tra quyền và ràng buộc nghiệp vụ phía server, xác nhận/phê duyệt phù hợp, giới hạn quyền, chống gọi trùng bằng idempotency, audit và xử lý lỗi không chắc giao dịch đã thực hiện hay chưa. Không tin tool call do model tạo như một phê duyệt.

**11. `temperature=0` có bảo đảm cùng kết quả và luôn gọi tool không?**  
Không. Hành vi còn phụ thuộc model, provider và runtime; cấu hình này không thay thế cơ chế ép tool và test.

**12. Đánh giá agent khác đánh giá câu trả lời cuối thế nào?**  
Ngoài correctness của output, đánh giá cách chọn tool, tham số, quan sát, số bước, xử lý lỗi, latency, chi phí và an toàn; câu trả lời tình cờ đúng không chứng minh đường đi đáng tin.

## 10. Checklist ôn nhanh

- [ ] Vẽ được vòng `model → tool call → tool result → model → final`.
- [ ] Giải thích khi nào dùng agent thay vì hàm hoặc workflow cố định.
- [ ] Viết được tool có tên, docstring, type hints/schema và validation.
- [ ] Biết dùng `messages` theo schema của agent thực tế; phân biệt history hiển thị với state đầy đủ.
- [ ] Nhận diện các sai lệch giữa Summary và slide; kiểm tra phiên bản API trước khi triển khai.
- [ ] Nêu được cách giới hạn vòng lặp, timeout, quyền tool, side effect và prompt injection.
- [ ] Thiết kế test cho tool, tool selection, hội thoại nhiều lượt, lỗi và an toàn.
- [ ] Trình bày được trade-off giữa chất lượng, độ tin cậy, latency, chi phí và khả năng quan sát.
