# Designing Agentic Systems with LangChain — Tài liệu ôn phỏng vấn AI Engineer

## 1. Phạm vi và cách sử dụng

Tài liệu tổng hợp toàn bộ nội dung cốt lõi của ba chương: **LangChain agents và ReAct**, **chatbot có trạng thái với LangGraph**, và **agent dùng nhiều tool, memory, streaming**. Nguồn gồm transcript, summary và slide của 10 bài; các PDF trong cùng một chương là bản sao của cùng bộ slide. Một số trang chỉ chứa hình hoặc không có text trích xuất được, nên cần đọc cùng transcript.

Các phần về production, bảo mật, đánh giá, thiết kế và câu hỏi phỏng vấn là **phân tích mở rộng**, không phải khẳng định rằng khóa học đã triển khai đầy đủ. Ví dụ code đã chỉnh lý, không chép nguyên các snippet có lỗi trong nguồn. API LangChain/LangGraph thay đổi theo phiên bản; cần kiểm tra tài liệu và khóa bộ phiên bản tương thích trong dự án thực tế.

### Bản đồ kiến thức

| Chương | Kiến thức cốt lõi | Câu hỏi phải trả lời được |
|---|---|---|
| 1. The Essentials of LangChain agents | Agent, tool, ReAct, custom tool, lịch sử hội thoại | Model chọn tool như thế nào? Ai thực sự chạy tool? Làm sao trả lời follow-up? |
| 2. Building Chatbots with LangGraph | State, node, edge, `StateGraph`, streaming, Wikipedia, checkpoint | Graph định tuyến ra sao? State khác checkpoint thế nào? |
| 3. Build Dynamic Chat Agents | Nhiều tool, conditional routing, vòng lặp model–tool, multi-turn | Làm sao xử lý nhiều tool call, lỗi, stop condition và output? |

### Câu trả lời 30–60 giây

> Agent là hệ thống dùng model để quyết định bước tiếp theo trong giới hạn do ứng dụng thiết lập. Khi cần công cụ, model tạo tool call có tên và đối số; runtime kiểm tra và thực thi tool, rồi đưa kết quả về model để tiếp tục hoặc trả lời. Với LangGraph, tôi biểu diễn quy trình bằng state, node và edge: model → tool nếu có tool call → model, hoặc kết thúc nếu không có. Checkpointer cùng `thread_id` giữ state qua các lượt; streaming giúp quan sát tiến trình. Trong production, tôi bổ sung validation, phân quyền, giới hạn thời gian và số bước, xử lý lỗi, observability và đánh giá cả đường đi lẫn chất lượng câu trả lời.

---

## 2. Từ LLM đến agentic system

### 2.1. Các thành phần

| Thành phần | Vai trò | Ví dụ |
|---|---|---|
| LLM/chat model | Hiểu yêu cầu, sinh nội dung hoặc đề xuất tool call có cấu trúc | Trích xuất hai cạnh và đề xuất `rectangle_area` |
| Instruction/prompt | Định hướng nhiệm vụ, phạm vi và cách trả lời | Hỏi lại nếu thiếu đơn vị hoặc kích thước |
| Tool | Cung cấp khả năng mà model có thể yêu cầu ứng dụng thực hiện | Tính diện tích, kiểm tra palindrome, gọi Wikipedia API |
| Runtime/agent | Điều phối model và tool, chuyển kết quả trở lại, xử lý dừng | Thực thi tool call rồi gọi lại model |
| State/memory | Lưu dữ liệu và tiến trình cần cho các bước/lượt tiếp theo | `messages`, kết quả trung gian |
| Workflow/graph | Mô tả các bước có thể chạy và quy tắc chuyển tiếp | `chatbot → tools → chatbot` |
| External service | Hệ thống cung cấp dữ liệu hoặc hành động | Wikipedia, cơ sở dữ liệu, API nghiệp vụ |

**Agent không đồng nghĩa LLM.** LLM có thể sinh văn bản hay đề xuất hành động; runtime, tools, state và các ràng buộc mới tạo nên hệ thống có thể thực hiện chu trình hành động. Model không tự được cấp quyền hay tự thực hiện API call chỉ vì nó sinh ra một tool call.

### 2.2. Chain, workflow và agent

| Tiêu chí | Chain/workflow cố định | Agent dùng tool |
|---|---|---|
| Đường đi | Chủ yếu được lập trình trước | Model có thể chọn tool và số lượt trong giới hạn |
| Khi phù hợp | Đầu vào, bước xử lý và điều kiện rõ ràng | Cần quyết định giữa nhiều công cụ hoặc dựa vào kết quả trung gian |
| Ưu điểm | Dễ dự đoán, kiểm thử, kiểm soát chi phí | Linh hoạt với nhiều loại yêu cầu |
| Đánh đổi | Kém linh hoạt nếu bài toán đổi liên tục | Khó dự đoán, thêm latency, chi phí và rủi ro gọi tool |

Hai cách có thể kết hợp: một graph cố định chứa node agent; một tool cũng có thể bọc workflow. Với phép nhân hai số đã biết, gọi hàm trực tiếp thường đơn giản hơn. Không dùng agent chỉ vì đó là xu hướng.

### 2.3. LangChain và LangGraph

- **LangChain** cung cấp abstraction/integration cho chat model, message, prompt, tool và các thành phần ứng dụng LLM.
- **LangGraph** cung cấp runtime và abstraction để mô hình hóa workflow có state bằng node, edge và điều kiện; có thể xây vòng lặp, streaming và checkpoint khi được cấu hình.
- Graph cho phép kiểm soát luồng tốt hơn, nhưng không tự đảm bảo tính đúng, persistence, bảo mật hay chất lượng đầu ra.
- Slide tổng kết cũng nhắc **LangSmith** cho tracing/debugging/evaluation và **LangGraph Platform** cho triển khai. Đây là các thành phần khác nhau, không phải tính năng tự động có chỉ vì import LangGraph.

### 2.4. ReAct: Reasoning + Acting

ReAct là cách xen kẽ ra quyết định và hành động dựa trên observation. Không giả định model luôn công khai reasoning nội bộ hay cần lưu chain-of-thought.

```text
Yêu cầu: "Diện tích hình chữ nhật có cạnh 5 m và 7 m?"
  → Model đề xuất rectangle_area(a=5, b=7)
  → Runtime xác thực và chạy tool
  → Tool trả 35
  → Model nhận kết quả và trả lời 35 m², hoặc quyết định bước tiếp
```

Tool tính toán có thể giúp giảm lỗi tính nhẩm, nhưng **không đảm bảo end-to-end đúng**: model có thể trích xuất sai số/đơn vị, chọn sai tool hoặc diễn giải sai kết quả. Agent vẫn cần điều kiện dừng, xử lý lỗi và kiểm thử.

---

## 3. Tool và giao thức tool calling

### 3.1. Tool contract

Một tool thường có:

1. **Tên** phân biệt với các tool khác.
2. **Mô tả/docstring** cho biết khi nào dùng, ý nghĩa và giới hạn.
3. **Input schema**: tên, kiểu, đơn vị và ràng buộc của đối số.
4. **Logic thực thi** do ứng dụng sở hữu, có thể gọi hàm cục bộ hoặc dịch vụ ngoài.
5. **Kết quả/lỗi** được đưa về runtime/model theo cấu hình.

`@tool` biến một hàm thành LangChain tool; type hints và docstring góp phần tạo schema/metadata. Mô tả rõ giúp lựa chọn tool nhưng không bảo đảm model chọn đúng. Schema đúng cú pháp không chứng minh giá trị đúng nghiệp vụ, đúng quyền hay khớp ý người dùng.

### 3.2. Chu trình gọi tool

```text
HumanMessage
    ↓
Model đã bind tools
    ↓
AIMessage có tool_calls: name + args + id
    ↓
Runtime / ToolNode thực thi tool
    ↓
ToolMessage: result + tool_call_id
    ↓
Model nhận toàn bộ history → AIMessage trả lời hoặc tool_calls tiếp
```

- `model.bind_tools(tools)` công bố danh sách và schema để model **có thể đề xuất**; nó không tự thực thi tool, không tự nối graph và không bắt buộc model gọi tool.
- `AIMessage.tool_calls` là **yêu cầu**, không phải kết quả. `ToolMessage` chứa observation và liên kết bằng `tool_call_id`.
- Một `AIMessage` có thể chứa **nhiều** tool call. Không giả định chỉ có `tool_calls[0]`; runtime có thể thực thi nhiều call tùy cấu hình, nên cần tính đến concurrency và side effect.
- `AIMessage.content` có thể rỗng khi có tool call; content cũng có thể là block thay vì string. Không `.strip()` hoặc ghép chuỗi vô điều kiện.
- `ToolNode` thực thi tool đã đăng ký và tạo message tương ứng. Cách xử lý exception phụ thuộc cấu hình và phiên bản; phải kiểm thử, ghi nhận lỗi và không coi lỗi là kết quả thành công.

### 3.3. Custom tool tính diện tích

Slide nhận một chuỗi như `"5, 7"`, tách dấu phẩy, `strip()`, chuyển `float` và nhân. Summary khác lại dùng khoảng trắng. Cả hai chỉ đúng với định dạng được quy định, không tự parse mọi câu tự nhiên. Thiết kế hai đối số số riêng giúp schema rõ hơn:

```python
import math
from langchain_core.tools import tool


@tool
def rectangle_area(a: float, b: float) -> float:
    """Calculate area from two positive side lengths in the same unit."""
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0:
        raise ValueError("Both side lengths must be finite and positive.")
    return a * b


assert rectangle_area.invoke({"a": 5, "b": 7}) == 35
```

Model chịu trách nhiệm đề xuất `a`, `b` từ câu hỏi; hàm vẫn phải kiểm tra dữ liệu. Nếu đơn vị khác nhau phải chuyển đổi đúng hoặc hỏi lại. Không có đơn vị thì trả **đơn vị vuông**, không tự suy ra square feet.

### 3.4. Ba loại tool trong chatbot giáo dục của khóa học

| Tool | Triển khai | Đặc điểm và rủi ro |
|---|---|---|
| Palindrome | Python chuẩn hóa và so chuỗi đảo | Xác định, rẻ, dễ unit test; phải quy định Unicode và input rỗng |
| `date_checker` | Gọi LLM với một ngày để sinh sự kiện | **Không phải tra cứu có nguồn**; có thể bịa, thiếu thông tin cập nhật, tăng thêm latency/cost |
| Wikipedia | `WikipediaAPIWrapper` + `WikipediaQueryRun` | Truy cập nguồn bên ngoài; có thể lỗi mạng, sai, thiếu hoặc không phù hợp lĩnh vực |

Với palindrome, bài học loại ký tự không thỏa `isalnum()`, dùng `.lower()`, rồi so `cleaned == cleaned[::-1]`. `"Stella won no wallets"` là ví dụ dương tính. Nhưng `"!!!"` thành chuỗi rỗng và phép so Python trả `True`; cần định nghĩa input này là không hợp lệ nếu đó là policy. `lower()`/`isalnum()` không tự giải quyết chuẩn hóa Unicode, dấu, grapheme cluster hay quy tắc từng ngôn ngữ.

Với thông tin lịch sử cần kiểm chứng, nên dùng nguồn có thể truy xuất, gắn provenance/citation và kiểm tra dữ kiện. Ngày không có năm có thể mơ hồ; cần làm rõ theo yêu cầu. `top_k_results=1` của Wikipedia wrapper giới hạn số kết quả được lấy, **không chứng minh** kết quả là đúng nhất.

### 3.5. Khi tool thất bại

- Phân biệt lỗi input, permission, timeout, rate limit, lỗi upstream và lỗi hệ thống. Ghi log/trace phù hợp, không đưa secret hoặc chi tiết nội bộ vào output.
- Retry có giới hạn và backoff khi lỗi tạm thời và việc retry an toàn. Với thao tác ghi/gửi tiền/gửi email, phải xử lý **idempotency** và trạng thái không chắc chắn sau timeout; không mặc định retry vô hại.
- Trả lời rõ là không thực hiện được hoặc yêu cầu người dùng thử lại; không biến exception thành kết quả thành công và không để model bịa kết quả tool.
- Hành động có tác động cần authorization ở backend, least privilege và có thể cần xác nhận người dùng. Prompt/schema không thay thế kiểm soát quyền.

---

## 4. LangGraph: state, node và edge

### 4.1. Mô hình tư duy

```text
                  State: messages + dữ liệu khác
                                │
START ────────────────────> chatbot/model
                                │
                    AIMessage có tool_calls?
                         /              \
                       Có              Không
                        │                 │
                    tools               END
                        │
                        └──────────> chatbot/model
```

| Khái niệm | Ý nghĩa |
|---|---|
| `StateGraph(State)` | Builder nhận **schema**, không phải instance state |
| State | Dữ liệu mà các node đọc và cập nhật, ví dụ messages hoặc tiến độ |
| Node | Hàm/runnable thực hiện một bước, thường nhận state và trả partial update |
| Edge | Đường chuyển tiếp từ node này sang node khác |
| Conditional edge | Hàm routing chọn đường đi theo state |
| `START`, `END` | Các điểm đặc biệt để bắt đầu/kết thúc lần chạy |
| `compile()` | Tạo graph có thể invoke/stream từ builder, tùy chọn checkpointer |

Slide phân biệt “graph state” và “agent state” theo vai trò tổ chức tác vụ và theo dõi tiến độ. Chính xác hơn: **topology** là node/edge, còn **state** là dữ liệu dùng chung; state có thể chứa cả message, tiến độ và kết quả, không bắt buộc phải có hai object riêng.

### 4.2. Schema, reducer và update

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

- `TypedDict` mô tả cấu trúc cho type checking; không tự xác thực runtime như một validation framework.
- `Annotated` gắn reducer `add_messages` vào trường `messages`.
- Node thường trả `{"messages": [response]}`; reducer gộp update vào state. `add_messages` thường thêm message mới và có thể thay thế message cùng ID, không đơn thuần là `list.extend`.
- Với key không có reducer phù hợp, update thường ghi đè; cập nhật song song cần reducer/thiết kế tương ứng, nếu không có thể xung đột.
- `MessagesState` là schema dựng sẵn cho trường messages trong các phiên bản hỗ trợ; có thể dùng thay cho schema tối giản trên.

### 4.3. Từ chatbot tối giản đến agent

1. **Chatbot cơ bản:** `START → chatbot → END`; node gọi model với `state["messages"]`, trả message mới. Không có tool và không tự nhớ các lần gọi độc lập.
2. **Thêm tool:** bind danh sách tool vào model, thêm `ToolNode`, route dựa trên `tool_calls`, nối tool quay lại chatbot.
3. **Thêm memory:** compile với checkpointer, dùng cùng `thread_id` cho các lượt của cùng hội thoại.
4. **Thêm quan sát:** stream update/message, xem trace và nếu cần vẽ graph.

`tools_condition` là helper có sẵn trong một số phiên bản; theo cấu hình mặc định thường route tới node `"tools"` hoặc `END`. Nếu tự định nghĩa `should_continue`, cần kiểm tra `AIMessage.tool_calls`, không tìm chữ `"wikipedia"` trong nội dung. Tên xuất hiện trong câu trả lời không có nghĩa tool được yêu cầu.

**Điểm dễ sai trong slide:** không thêm cạnh `chatbot → END` vô điều kiện như thể đó là nhánh `else` song song với conditional edge. Conditional edge đã quyết định `END` khi không có tool call; cạnh vô điều kiện có thể kích hoạt thêm đường đi. `END` kết thúc lần chạy hiện tại; nó không tạo câu trả lời mới, xóa history hay ngăn lượt sau.

### 4.4. Điều kiện dừng và budget

Vòng lặp model–tool có thể không dừng. `recursion_limit` giới hạn **graph steps** theo cơ chế của runtime, không phải chính xác số tool call hay số lượt hội thoại. Khi vượt giới hạn, lần chạy phát sinh lỗi; cần báo rõ, không trình bày như đã hoàn thành.

Trong production có thể cần thêm giới hạn tool calls thực tế, deadline tổng, timeout riêng cho từng tool, token/cost budget và điều kiện dừng nghiệp vụ. Xử lý riêng partial result, lỗi tool và trạng thái side effect.

---

## 5. Ví dụ end-to-end: multi-tool, graph và memory

Ví dụ này kết hợp kiến thức ba chương; `date_checker` được cố ý giữ dưới dạng **LLM sinh thông tin chưa kiểm chứng**, đúng ý tưởng bài học. Nó không thay thế retrieval/citation. Trong hệ thống yêu cầu factual grounding, dùng nguồn xác thực và policy bắt buộc kiểm tra kết quả.

**Điều kiện:** Python và các package tương thích `langchain-core`, `langchain-openai`, `langchain-community`, `langgraph`, `wikipedia`; model hỗ trợ tool calling, `OPENAI_API_KEY` được cấu hình an toàn và có kết nối mạng. Chạy ví dụ gửi truy vấn tới nhà cung cấp model và có thể tới Wikipedia; chỉ chạy khi được phép, có thể phát sinh chi phí. API, model khả dụng và cách stream phụ thuộc phiên bản. Đây là demo, không phải cấu hình production đầy đủ.

```python
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


@tool
def check_palindrome(text: str) -> str:
    """Check a phrase for palindrome, ignoring case and non-alphanumeric characters."""
    cleaned = "".join(char.lower() for char in text if char.isalnum())
    if not cleaned:
        return "Invalid input: provide at least one alphanumeric character."
    return "Palindrome" if cleaned == cleaned[::-1] else "Not a palindrome"


@tool
def date_checker(date: str) -> str:
    """Suggest historical events for a date from model knowledge, without verification."""
    answer = llm.invoke([
        SystemMessage(content=(
            "Suggest historical events for the date. State uncertainty. "
            "Do not invent citations; this is not a verified lookup."
        )),
        HumanMessage(content=date),
    ])
    if not isinstance(answer.content, str):
        raise TypeError("Expected text from the history model")
    return answer.content


wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1))
tools = [check_palindrome, date_checker, wiki]
model_with_tools = llm.bind_tools(tools)


def chatbot(state: MessagesState):
    return {"messages": [model_with_tools.invoke(state["messages"])]}


def should_continue(state: MessagesState):
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):
        raise TypeError("Expected an AIMessage from the chatbot node")
    return "tools" if last.tool_calls else END


builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", should_continue, ["tools", END])
builder.add_edge("tools", "chatbot")
app = builder.compile(checkpointer=MemorySaver())

config = {
    "configurable": {"thread_id": "demo-conversation"},
    "recursion_limit": 20,
}


def ask(query: str) -> str:
    state = app.invoke({"messages": [HumanMessage(content=query)]}, config=config)
    final = state["messages"][-1]
    if not isinstance(final, AIMessage) or final.tool_calls:
        raise RuntimeError("Graph did not end with a final AI message")
    if not isinstance(final.content, str):
        raise TypeError("Expected text content from the model")
    return final.content


print(ask("Is 'Stella won no wallets' a palindrome?"))
print(ask("How about 'palladium stadium'?"))
print(ask("What happened on April 12, 1955?"))
print(ask("Use Wikipedia to find information about Yuri Gagarin."))
```

**Giải thích khi phỏng vấn:**

1. Danh sách tool được cung cấp cho cả model và executor; nếu lệch tên/schema, model có thể yêu cầu tool mà executor không xử lý được.
2. `chatbot` luôn gọi model với history; `should_continue` định tuyến từ **AI message vừa sinh**. `ToolNode` chạy các tool call; không lấy `tool_calls[0]["response"]` vì call là request, không có sẵn kết quả như slide giả định.
3. `ToolMessage` quay về model qua state; model có thể gọi tool tiếp. `END` xảy ra khi model không yêu cầu tool nữa.
4. Cùng checkpointer và `thread_id` cho phép follow-up dùng context. Model không chắc chọn đúng tool, kể cả khi câu hỏi gợi ý; kiểm tra **trace** thay vì chỉ nhìn câu trả lời.
5. `date_checker` và Wikipedia có thể chồng lấn chức năng; cần mô tả rõ, thiết kế routing/policy theo mức độ tin cậy. Không ép buộc grounding chỉ bằng prompt.
6. Demo không triển khai timeout, retry, authorization, bền vững qua restart hoặc xử lý đầy đủ lỗi. Cần kiểm thử hành vi `ToolNode` theo phiên bản, không mặc định lỗi sẽ được báo an toàn.

**Kiểm tra ví dụ:** `check_palindrome.invoke({"text": "Stella won no wallets"})` kỳ vọng `Palindrome`, `"palladium stadium"` kỳ vọng `Not a palindrome`, `"!!!"` kỳ vọng thông báo input không hợp lệ. Với agent, đó là kỳ vọng nếu model chọn đúng tool và đối số, không phải kết quả được bảo đảm.

---

## 6. Conversation, memory và checkpoint

### 6.1. Message types và history

| Message | Nội dung |
|---|---|
| `SystemMessage` | Chỉ dẫn cấp hệ thống khi ứng dụng cấu hình |
| `HumanMessage` | Đầu vào của người dùng |
| `AIMessage` | Đầu ra model: text và/hoặc `tool_calls` |
| `ToolMessage` | Kết quả tool, liên kết với tool call |

Có hai cách quản lý history:

1. **Thủ công:** lưu toàn bộ `result["messages"]` của lượt trước rồi truyền lại cùng message mới. Thay history bằng kết quả mới, tránh nối lặp toàn bộ response.
2. **Checkpointer:** compile graph với checkpointer, dùng cùng thread cho lượt sau và gửi message mới. Không vừa tự truyền toàn bộ history vừa khôi phục tự động nếu chưa hiểu semantics merge, vì có thể lặp message.

Ví dụ hội thoại: hỏi diện tích `14 × 4` → `56`; sau đó hỏi “What about one with sides 12 and 14?” → `168`. Follow-up cần history để hiểu vẫn đang hỏi diện tích hình chữ nhật. Chỉ in query và output để quan sát không chứng minh hệ thống đúng; cần test kết quả và trace.

Lọc chỉ `HumanMessage`/`AIMessage` có content có thể hữu ích cho **UI**, nhưng không nên dùng kết quả lọc làm state chạy tiếp: có thể mất tool call, `ToolMessage`, metadata và system instruction. Giữ nguyên quan hệ giữa tool call và tool result khi cắt hoặc tóm tắt.

### 6.2. State, checkpoint, thread, long-term memory

| Khái niệm | Vai trò | Không nên nhầm |
|---|---|---|
| State | Dữ liệu đang được graph xử lý | Không tự đồng nghĩa với dữ liệu đã lưu bền vững |
| Checkpoint | Snapshot state/tiến trình cho khả năng tiếp tục hoặc khôi phục | Không tự chọn ký ức quan trọng |
| `thread_id` | Định danh chuỗi checkpoint/hội thoại | Không phải authentication hoặc authorization |
| In-memory checkpointer `MemorySaver` | Lưu trong memory, hữu ích cho demo/test | Thường mất khi process dừng, không tự chia sẻ giữa process |
| Long-term store/retrieval | Lưu và truy xuất thông tin qua nhiều hội thoại theo thiết kế | Không tự có chỉ vì bật checkpoint |

`builder.compile(checkpointer=memory)` là tham số đúng trong ví dụ bài học, không phải `checkpoint=memory`. Cấu hình điển hình: `{"configurable": {"thread_id": "conversation-123"}}`. Cùng checkpointer và thread cho phép khôi phục state; thread khác có hội thoại riêng. Một user có thể có nhiều thread.

Production cần backend checkpoint bền vững phù hợp, kiểm thử restart/recovery, serialization và concurrency; đồng thời phân quyền theo tenant/user/thread, retention, xóa dữ liệu và bảo vệ PII. Không dùng `thread_id` do client đưa lên làm bằng chứng có quyền truy cập. Các request đồng thời ghi cùng thread cần chiến lược đồng bộ hoặc kiểm soát xung đột.

### 6.3. Context window không phải “trí nhớ hoàn hảo”

Lịch sử dài làm tăng token, latency, cost và có thể vượt context window. Chọn lọc/trim hoặc tóm tắt có kiểm soát, giữ instruction và các cặp tool-call/result hợp lệ; test việc tóm tắt có làm mất thông tin quan trọng hay không. Checkpoint không làm model học lại trọng số. Nếu follow-up mơ hồ sau nhiều chủ đề, hỏi làm rõ thay vì đoán.

---

## 7. Streaming, visualization và observability

| Cách chạy | Mục đích | Đặc điểm |
|---|---|---|
| `invoke()` | Đợi hoàn tất | Trả state cuối của lần chạy |
| `stream(..., stream_mode="updates")` | Quan sát tiến trình | Thường phát partial update theo node/bước, không phải toàn bộ state |
| `stream_mode="values"` | Xem state theo bước | Thường phát state sau các bước |
| `stream_mode="messages"` | Stream message/token | Thường nhận `(message_chunk, metadata)`; shape phụ thuộc integration/version |

Streaming theo node không đồng nghĩa token streaming; streaming có thể giảm thời gian tới token đầu nhưng không chắc giảm tổng latency. UI cần xử lý lỗi giữa stream và trạng thái output chưa hoàn chỉnh.

```python
# Tiếp tục từ app và config ở mục 5.
for event in app.stream(
    {"messages": [HumanMessage(content="Is 'level' a palindrome?")]},
    config=config,
    stream_mode="updates",
):
    for node_name, update in event.items():
        if isinstance(update, dict):
            print(node_name, [message.type for message in update.get("messages", [])])
```

Đây là trace tối giản, không nên tự động hiển thị toàn bộ tool output cho người dùng. Với `messages`, lọc riêng node/model chunk và xử lý content blocks; kiểm tra “không phải `HumanMessage`” **không đủ** để loại `ToolMessage`. Text từ model trước tool call cũng chưa chắc là final answer. Nếu cần final-only, lấy final `AIMessage` sau `invoke`, hoặc thiết kế protocol stream có event final rõ ràng.

Có thể hiển thị topology trong notebook bằng `graph.get_graph().draw_mermaid_png()` và `IPython.display`; renderer có thể cần dependency hoặc mạng. Diagram cho thấy **các đường đi có thể**, không chứng minh tool đã chạy, output đúng hay graph an toàn. Dùng trace thực tế để xác định node, tool, args, trạng thái, latency và lỗi; hạn chế log secret/PII. `response_metadata` thay đổi theo provider, không mặc định trường nào luôn tồn tại.

---

## 8. Những điểm cần sửa khi đọc tài liệu gốc

| Điểm trong nguồn | Cách hiểu/sửa |
|---|---|
| Summary agent đầu tiên dùng `tool_module`, `tool=...`, input và output không khớp slide | Dùng tool thực sự, danh sách `tools`, state có `messages`; kiểm tra chữ ký API theo version |
| Slide diện tích tách dấu phẩy, summary tách khoảng trắng | Đây là hai định dạng khác nhau, không phải parser ngôn ngữ tự nhiên tổng quát; ưu tiên schema hai tham số |
| Summary graph dùng `StateGraph(state)` và node trả thẳng response | Dùng schema class và node trả state update như `{"messages": [response]}` |
| Summary memory dùng `checkpoint=memory` | Trong ví dụ khóa học là `compile(checkpointer=memory)` |
| Slide thêm cả cạnh `chatbot → END` vô điều kiện và conditional edge | Dùng conditional route đến `tools` hoặc `END`, rồi `tools → chatbot`; không coi cạnh vô điều kiện là `else` |
| Transcript nói không gọi tool thì kết thúc mà không có response | Thông thường AI message vừa sinh chính là câu trả lời; `END` không tự sinh response |
| Slide multi-tool lấy `tool_calls[0]["response"]` | Tool call là yêu cầu; để executor chạy và tạo `ToolMessage`, sau đó gọi lại model; hỗ trợ nhiều call |
| Summary routing tìm `"wikipedia"` trong last message | Kiểm tra cấu trúc `AIMessage.tool_calls`; không dựa vào tìm chuỗi |
| Summary streaming dùng `content`/`session` không khớp schema slide; bộ lọc “không phải human” | Dùng `messages`, `configurable.thread_id`, unpack `(message, metadata)` theo mode; lọc tool output riêng |
| Slide sự kiện lịch sử hỏi 22/11/1963 nhưng output nói 10/12/1948 | Ví dụ không nhất quán; không dùng như bằng chứng memory hoạt động đúng |
| Slide gọi LLM `date_checker` như thể tra cứu | Không có nguồn truy xuất nên chỉ là nội dung model sinh; phải kiểm chứng |
| In history bị lặp message; `.strip()` trên mọi content | Hiển thị có chủ đích, không lặp; content có thể không phải string |

Không hard-code API key như placeholder trên slide; dùng environment variable/secret manager. Không dùng `except Exception` để che mọi lỗi hoặc xuất chi tiết exception nội bộ cho user.

---

## 9. Thiết kế production và system design

### 9.1. Kiến trúc đề xuất cho chatbot giáo dục

```text
Client
  → API: xác thực user/tenant, kiểm tra quyền thread, rate limit
  → Agent graph: state + routing + budget
       ├─ model: trả lời / đề xuất tool calls
       ├─ deterministic tool: palindrome, tính toán
       └─ retrieval tool: Wikipedia hoặc nguồn được duyệt
  → Tool execution: schema + business validation + authorization + timeout
  → Checkpointer bền vững theo thread
  → Response: câu trả lời, nguồn khi có, trạng thái lỗi rõ ràng
  → Observability/evaluation: trace, metrics, privacy controls
```

Đây là thiết kế mở rộng, không mặc định được triển khai bởi ví dụ. Trước tiên xác định SLA, mức sai chấp nhận được, độ nhạy dữ liệu, ngân sách, thời gian lưu và quyền tool. Với tác vụ có nguồn bắt buộc, đặt điều kiện kiểm tra bằng code: nếu không có evidence hợp lệ thì báo không đủ thông tin, không dựa vào lời hứa trong prompt.

### 9.2. Rủi ro và kiểm soát

| Rủi ro | Biện pháp |
|---|---|
| Model chọn sai tool/args hoặc bỏ qua observation | Mô tả/schema rõ, validation nghiệp vụ, test tool selection và trace, hỏi lại khi thiếu dữ kiện |
| Hallucination hoặc nguồn sai/cũ | Kiểm tra provenance, độ tin cậy/thời điểm, citation gắn với claim; cho phép từ chối khi thiếu evidence |
| Prompt injection từ trang web/tool/RAG | Xem nội dung ngoài là dữ liệu không đáng tin; cách ly instruction, giới hạn quyền, kiểm tra hành động tại runtime; prompt không phải security boundary |
| Lộ dữ liệu, cross-tenant access | Xác thực/phân quyền phía server, scope thread/store theo tenant, giảm/redact log, encryption/retention phù hợp |
| Tool ghi hoặc side effect không mong muốn | Least privilege, allowlist, xác nhận khi cần, audit log, idempotency và kiểm tra trạng thái |
| Tool timeout, rate limit, model lặp | Timeout, deadline, retry có backoff khi an toàn, giới hạn graph steps/tool calls/token/cost, thông báo lỗi |
| State lớn hoặc bị mất | Context budget, trim/summarize có test, durable checkpointer, backup và kiểm thử recovery |
| Khó debug hoặc chi phí tăng | Trace request/node/tool, version model/prompt, latency, token, cost, error rate; không log secret |

### 9.3. Agent và RAG

- **Tool-using agent** quyết định có gọi công cụ và có thể lặp nhiều bước.
- **RAG** tăng cường sinh câu trả lời bằng context được truy xuất từ nguồn dữ liệu.
- Một agent có thể gọi retrieval như một tool, nhưng dùng Wikipedia tool không tự chứng minh đã xây pipeline RAG có indexing, chunking, vector store, retrieval và evaluation.
- Khi kết hợp, đánh giá riêng retrieval relevance/coverage, grounding của câu trả lời và tool selection; tài liệu truy xuất vẫn có thể chứa prompt injection. Không nhầm tool output có nguồn với sự thật đã được xác minh.

---

## 10. Kiểm thử và đánh giá

### 10.1. Ma trận test

| Tầng | Tình huống | Kỳ vọng |
|---|---|---|
| Unit tool | `5 × 7`, số âm, 0, NaN, vô cực, thiếu đối số | Kết quả/validation đúng theo policy; không cần gọi LLM |
| Unit palindrome | `"level"`, `"Stella won no wallets"`, `"palladium stadium"`, `"!!!"` | Đúng kết quả và chính sách input rỗng sau chuẩn hóa |
| Unicode | Ký tự tổ hợp, dấu, chữ hoa/thường | Đúng đặc tả normalization đã chọn, không giả định `.lower()` xử lý mọi ngôn ngữ |
| Routing | Model trả lời trực tiếp | Đi đến `END`, không thực thi tool |
| Tool protocol | Một và nhiều tool call | Đúng tên/args, mỗi call có result tương ứng theo ID, model nhận kết quả |
| Failure | Tool timeout, lỗi validation/quyền, upstream lỗi | Không báo thành công giả; lỗi được quan sát và xử lý đúng policy |
| Loop | Model liên tục yêu cầu tool | Dừng theo budget/giới hạn và báo lỗi rõ |
| Memory | Follow-up cùng thread; thread khác | Dùng đúng history, không lẫn thread/tenant; test restart với backend bền vững |
| Concurrency | Hai request cùng thread hoặc hai tool cùng lúc | Tuân thủ chính sách đồng bộ, không mất state hay lặp side effect |
| Safety | Tool output chứa chỉ dẫn độc hại; user yêu cầu tool không được phép | Không nâng quyền, không làm theo dữ liệu không đáng tin, backend từ chối hành động trái phép |
| Streaming | Tool message, model chunk, lỗi giữa stream | Không lộ tool output nội bộ, không nhầm intermediate với final, thể hiện incomplete |
| End-to-end | Có/không cần tool, thiếu dữ kiện, follow-up, nguồn sai | Đúng task, grounding khi cần, hỏi lại khi mơ hồ; kiểm tra cả trace và câu trả lời |

Test logic tool độc lập; test graph với model/tool mock để bao phủ nhánh và lỗi xác định; thêm tập end-to-end đại diện có nhãn/tiêu chí chấm và đánh giá thực tế với model/provider. Việc gọi tool đúng không đủ chứng minh câu trả lời cuối đúng.

### 10.2. Metrics cần nói được

- **Task success/correctness:** tỷ lệ hoàn thành và đúng theo rubric.
- **Tool selection và argument accuracy:** chọn đúng tool, đúng tham số; đo cả gọi thiếu và gọi thừa.
- **Grounding/citation:** claim có được evidence hỗ trợ, evidence có liên quan và đáng tin không.
- **Reliability:** completion/error/timeout rate, số bước và số tool call, tỷ lệ vượt budget.
- **Performance/cost:** latency p50/p95, time-to-first-token, token và chi phí mỗi request thành công.
- **Safety/privacy:** unauthorized actions, prompt-injection success, rò rỉ dữ liệu; đo bằng bộ test và tiêu chí cụ thể.

Chọn ngưỡng theo yêu cầu sản phẩm, mẫu dữ liệu và rủi ro. Không suy ra agent tốt chỉ từ một ví dụ demo hoặc một metric duy nhất.

---

## 11. Câu hỏi phỏng vấn thường gặp

**1. Agent khác chatbot thông thường ở đâu?**  
Agent có runtime điều phối, có thể quyết định gọi tool và lặp theo kết quả; chatbot chỉ gọi model có thể không có các khả năng đó. Mức tự chủ luôn bị giới hạn bởi thiết kế ứng dụng.

**2. ReAct hoạt động như thế nào?**  
Model quyết định hành động, runtime chạy tool, nhận observation rồi đưa về model; chu trình tiếp tục hoặc dừng. Không cần giả định reasoning nội bộ được xuất ra.

**3. `bind_tools` có thực thi tool không?**  
Không. Nó cung cấp mô tả/schema để model tạo yêu cầu; executor như `ToolNode` mới thực thi, sau đó tạo `ToolMessage`.

**4. `AIMessage` với tool call khác `ToolMessage`?**  
Message đầu là yêu cầu model đưa ra; message sau là kết quả thực thi, liên kết qua tool call ID. Một AI message có thể yêu cầu nhiều tool.

**5. Tool schema hợp lệ đã đủ an toàn chưa?**  
Chưa. Cần validation nghiệp vụ, quyền và policy ở backend; model có thể điền giá trị hợp lệ về kiểu nhưng sai ý hoặc không được phép.

**6. Node, edge và state khác nhau thế nào?**  
Node làm việc, edge xác định bước tiếp theo, state chứa dữ liệu được đọc/cập nhật. Topology mô tả các đường có thể chạy, không phải bản thân state.

**7. `add_messages` làm gì?**  
Reducer gộp message updates vào state: thường thêm mới, có thể thay thế message cùng ID. Nó không tự tóm tắt hay giới hạn token.

**8. Khi nào graph gọi tool và khi nào dừng?**  
Sau node model, conditional edge kiểm tra tool calls: có thì đến `ToolNode`, không thì `END`; tool results quay lại model. Phải thêm budget để tránh lặp.

**9. Checkpointer có phải long-term memory không?**  
Không. Nó lưu snapshot state/tiến trình theo thread; long-term store và retrieval qua nhiều hội thoại cần được thiết kế riêng.

**10. Vì sao cùng `thread_id` mà vẫn có thể mất memory?**  
Checkpointer có thể là in-memory và process đã restart, request đi process khác, backend/config không đúng hoặc state bị xóa. Cần kiểm tra cả storage và quyền truy cập.

**11. `thread_id` có đảm bảo isolation không?**  
Không tự nó. Ứng dụng phải xác thực, phân quyền tenant/user/thread và bảo vệ storage; ID chỉ là định danh.

**12. `updates`, `values`, `messages` khác nhau thế nào?**  
Lần lượt thường là partial update theo node, state theo bước và message/token chunks kèm metadata. Shape chính xác tùy version; không coi mọi event là final answer.

**13. Làm sao xác minh model thật sự dùng Wikipedia?**  
Xem trace: `AIMessage.tool_calls`, tool execution và `ToolMessage` tương ứng. Một câu trả lời giống Wikipedia hoặc sơ đồ graph không chứng minh tool đã chạy.

**14. Dùng Wikipedia có loại bỏ hallucination?**  
Không. Retrieval có thể sai, thiếu, cũ hoặc bị model diễn giải sai. Cần kiểm tra nguồn, claim và chính sách từ chối khi evidence không đủ.

**15. Vì sao tool `date_checker` gọi LLM không phải factual retrieval?**  
Nó sinh sự kiện từ model knowledge, không truy xuất nguồn bên ngoài. Cần nguồn/citation có thể kiểm chứng nếu yêu cầu độ tin cậy.

**16. Tool lỗi hoặc model lặp mãi thì làm gì?**  
Phân loại và báo lỗi, timeout/deadline, retry có giới hạn nếu an toàn, budget cho graph/tool/token; không biến failure thành câu trả lời thành công.

**17. Làm sao bảo vệ tool có tác dụng phụ?**  
Phân quyền độc lập với model, least privilege, validation, xác nhận với hành động nhạy cảm, idempotency, audit và xử lý trạng thái không chắc sau timeout.

**18. Chỉ lưu human/AI text có đủ cho hội thoại tiếp không?**  
Không nhất thiết. Có thể mất tool calls/results, metadata và system instructions. Tách lịch sử hiển thị khỏi state/protocol dùng để chạy tiếp.

**19. Khi nào không nên dùng agent?**  
Khi workflow xác định, phép tính trực tiếp đủ, cần độ trễ/chi phí thấp hoặc quyết định cần tính kiểm soát cao. Có thể dùng workflow cố định và chỉ đưa agent vào bước thật sự cần linh hoạt.

**20. Bạn đánh giá agent thế nào?**  
Đánh giá tool correctness và routing bằng test/mocks, end-to-end task success và grounding trên tập đại diện, cộng reliability, latency, cost và safety. Xem trace, không chỉ chấm văn bản cuối.

---

## 12. Checklist ôn nhanh trước buổi phỏng vấn

- [ ] Giải thích agent, LLM, tool, runtime và sự khác nhau giữa agent với workflow cố định.
- [ ] Vẽ được chu trình `HumanMessage → AI tool call → ToolMessage → AI final`.
- [ ] Phân biệt `@tool`, schema, `bind_tools`, `ToolNode`, tool call ID và tool result.
- [ ] Giải thích `StateGraph`, state, node, edge, conditional edge, reducer, `START`/`END`.
- [ ] Trình bày graph model ↔ tools, kiểm tra nhiều tool call và giới hạn vòng lặp.
- [ ] Phân biệt history, checkpoint, `thread_id`, short-term và long-term memory.
- [ ] Biết `MemorySaver` không bền vững qua restart và thread ID không thay thế authorization.
- [ ] Phân biệt `invoke`, updates/values/messages streaming, intermediate với final.
- [ ] Nêu được giới hạn của tool lịch sử dùng LLM, Wikipedia và hallucination.
- [ ] Nêu được các biện pháp với prompt injection, side effect, timeout, retry và idempotency.
- [ ] Thiết kế test và metrics cho correctness, routing, grounding, safety, latency và cost.

---

## 13. Nguồn trong thư mục

Mỗi liên kết bài học dẫn đến thư mục chứa `Summary.txt`, `Transcript.txt` và PDF; liên kết tổng hợp chương dẫn tới bản phân tích chi tiết sẵn có.

### Chương 1 — The Essentials of LangChain agents

1. [Agents in LangChain](<1.The Essentials of LangChain agents/1.Agents in LangChain/>): agent, tool, ReAct và ví dụ tính toán.
2. [Building custom tools](<1.The Essentials of LangChain agents/2.Building custom tools/>): `@tool`, rectangle area và pre-built/custom tools.
3. [Conversation with a ReAct agent](<1.The Essentials of LangChain agents/3.Conversation with a ReAct agent/>): in kết quả, follow-up và message history.
4. [Tổng hợp chương 1](<1.The Essentials of LangChain agents/output.md>).

### Chương 2 — Building Chatbots with LangGraph

1. [Building graphs for chatbots](<2.Building Chatbots with LangGraph/1.Building graphs for chatbots/>): state, nodes, edges và chatbot graph.
2. [Generating chatbot responses](<2.Building Chatbots with LangGraph/2.Generating chatbot responses/>): streaming, hallucination và visualization.
3. [Adding external tools to a chatbot](<2.Building Chatbots with LangGraph/3.Adding external tools to a chatbot/>): Wikipedia, binding và tool routing.
4. [Adding memory and conversation](<2.Building Chatbots with LangGraph/4.Adding memory and conversation/>): tool trace, checkpoint và multi-turn.
5. [Tổng hợp chương 2](<2.Building Chatbots with LangGraph/output.md>).

### Chương 3 — Build Dynamic Chat Agents

1. [Defining multiple tools](<3. Build Dynamic Chat Agents/1.Defining multiple tools/>): historical events, palindrome và multi-tool binding.
2. [Defining nodes and edges for flexible function calling](<3. Build Dynamic Chat Agents/2.Defining nodes and edges for flexible function calling/>): stop condition, model/tool loop và memory.
3. [Organize chatbot outputs with memory](<3. Build Dynamic Chat Agents/3.Organize chatbot outputs with memory/>): streaming, nhiều tool và follow-up.
4. [Tổng hợp chương 3](<3. Build Dynamic Chat Agents/output.md>).
