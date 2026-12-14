# Building Chatbots with LangGraph — Ôn phỏng vấn AI Engineer

## 1. Phạm vi và bản đồ kiến thức

Tài liệu tổng hợp bốn bài trong thư mục, đối chiếu **transcript, summary và slide**. Phần kiến thức nền, ví dụ kỹ thuật, lưu ý production và câu hỏi phỏng vấn được bổ sung để hỗ trợ thực hành; không phải mọi chi tiết đều xuất hiện trong khóa học.

| Bài | Tài liệu nguồn | Nội dung chính |
|---|---|---|
| 1. Building graphs for chatbots | [Transcript](<1.Building graphs for chatbots/Transcript.txt>), [Summary](<1.Building graphs for chatbots/Summary.txt>), [slide](<1.Building graphs for chatbots/chapter2.pdf>) | State, node, edge, `StateGraph`, chatbot node |
| 2. Generating chatbot responses | [Transcript](<2.Generating chatbot responses/Transcript.txt>), [Summary](<2.Generating chatbot responses/Summary.txt>), [slide](<2.Generating chatbot responses/chapter2 (1).pdf>) | Stream graph updates, response metadata, hallucination, visualization |
| 3. Adding external tools to a chatbot | [Transcript](<3.Adding external tools to a chatbot/Transcript.txt>), [Summary](<3.Adding external tools to a chatbot/Summary.txt>), [slide](<3.Adding external tools to a chatbot/chapter2.pdf>) | Wikipedia, tool binding, `ToolNode`, conditional routing |
| 4. Adding memory and conversation | [Transcript](<4.Adding memory and conversation/Transcript.txt>), [Summary](<4.Adding memory and conversation/Summary.txt>), [slide](<4.Adding memory and conversation/chapter2 (1).pdf>) | Quan sát tool call, checkpoint, `thread_id`, hội thoại nhiều lượt |

Bốn PDF có cùng SHA-256, là các bản sao của cùng bộ slide 42 trang. Trang 42 không có text trích xuất được; transcript được dùng bổ sung để đối chiếu nội dung.

### Câu trả lời 30 giây

> Tôi xây chatbot bằng `StateGraph`: state chứa `messages` với reducer `add_messages`; node chatbot gọi LLM và trả lại message mới. Với tool calling, model được `bind_tools`, sau đó `tools_condition` định tuyến sang `ToolNode` khi model yêu cầu tool, hoặc kết thúc khi không cần tool. Kết quả tool quay lại model để tạo câu trả lời. Tôi compile graph với checkpointer và dùng `thread_id` ổn định cho từng hội thoại để giữ state qua nhiều lượt. Trong production, tôi bổ sung giới hạn vòng lặp, kiểm soát quyền, quan sát lỗi và đánh giá chất lượng.

```text
                  messages / state
                        |
START ───────────> chatbot (LLM)
                        |
                có yêu cầu tool?
                   /          \
                Có             Không
                |                |
             tools              END
                |
                └──────────> chatbot

Checkpointer lưu state theo thread; streaming cho thấy các bước khi graph chạy.
```

**Ba trục cần phân biệt:** graph mô tả luồng điều khiển; state lưu dữ liệu chạy; checkpointer lưu các snapshot của state để tiếp tục hội thoại hoặc workflow.

---

## 2. Graph, state, node và edge

### 2.1. Các khái niệm

| Thành phần | Vai trò | Ví dụ |
|---|---|---|
| `StateGraph` | Builder khai báo schema state, node và đường đi | `StateGraph(State)` |
| State | Dữ liệu dùng chung được node đọc và cập nhật | `messages`, tài liệu tìm được, kết quả kiểm tra |
| Node | Hàm hoặc runnable thực hiện một bước, nhận state và trả update | gọi LLM, gọi tool |
| Edge | Quyết định node tiếp theo | `START → chatbot` |
| Conditional edge | Chọn đường đi theo state/kết quả của hàm routing | có tool call → `tools`; không có → `END` |
| `START`, `END` | Các điểm đặc biệt để bắt đầu/kết thúc luồng | `add_edge(START, "chatbot")` |
| `compile()` | Kiểm tra/lắp ráp builder thành graph có thể chạy | `graph = builder.compile()` |

Slide gọi graph state là nơi tổ chức các tác vụ và agent state là nơi theo dõi tiến độ. Chính xác hơn, **topology của graph** mô tả các node/edge và luồng thực thi; **state** là dữ liệu mà các bước đọc/cập nhật. Một schema state có thể gồm cả lịch sử, tiến độ, kết quả trung gian và những trường khác — không nhất thiết chỉ là text hay có hai state object riêng.

### 2.2. State schema và reducer

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

- `TypedDict` mô tả cấu trúc dictionary cho công cụ kiểm tra kiểu; không tự xác thực dữ liệu runtime như một validation framework.
- `Annotated` gắn metadata reducer vào trường `messages`.
- `add_messages` hợp nhất update message vào danh sách hiện có: thông thường thêm message mới; nếu có cùng message ID, message hiện có có thể được thay thế. Không nên xem nó là phép nối list thuần túy hoặc cơ chế tự giới hạn context.
- Nếu không chỉ định reducer phù hợp, update của một key thường ghi đè giá trị trước đó; với các node chạy song song, cách xử lý xung đột phụ thuộc schema/reducer và phiên bản.
- Node nên trả **partial state update**, ví dụ `{"messages": [response]}`, thay vì trả trực tiếp `AIMessage`. Reducer quyết định cách update được gộp.

### 2.3. Chatbot tối giản

```python
from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = ChatOpenAI(model="gpt-4o-mini")


def chatbot(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()

result = graph.invoke({"messages": [("user", "Who is Mary Shelley?")]})
print(result["messages"][-1].content)
```

Chu trình: tạo input state → bắt đầu tại `START` → chatbot nhận messages → model tạo `AIMessage` → reducer gộp update → `END` → `invoke()` trả state cuối. Ví dụ này **không có tool hay checkpointer**: các lần gọi độc lập không tự nhớ nhau, trừ khi ứng dụng tự truyền lại lịch sử.

**Lưu ý:** một số snippet trong `Summary.txt` viết `StateGraph(state)` với instance, trả thẳng kết quả LLM hoặc dùng chữ ký `add_node` khác. Nên dùng schema class và partial update như trong slide/ví dụ trên, đồng thời kiểm tra API theo phiên bản đang cài.

---

## 3. Messages, streaming và quan sát graph

### 3.1. Các loại message thường gặp

| Loại | Ý nghĩa |
|---|---|
| `HumanMessage` | Nội dung người dùng gửi |
| `AIMessage` | Nội dung hoặc yêu cầu gọi tool do model tạo |
| `ToolMessage` | Kết quả tool trả về, gắn với tool call tương ứng |
| `SystemMessage` | Chỉ dẫn cấp hệ thống cho model, khi ứng dụng dùng |

Một `AIMessage` có tool call có thể có `content` rỗng; đó không nhất thiết là lỗi. Sau khi tool chạy, model thường được gọi lại với kết quả trước khi tạo câu trả lời cuối. `response_metadata` có thể chứa model, finish reason, token usage… tùy provider và phiên bản; không giả định mọi trường luôn có.

### 3.2. `invoke` và `stream`

- `graph.invoke(input)` chờ graph hoàn thành và trả state cuối.
- `graph.stream(input, stream_mode="updates")` trả các **update theo bước/node** khi chạy. Trong mode này, event thường là dictionary có key tên node, value là partial update. Không nhầm từng update với toàn bộ state.
- `stream_mode="values"` phát state sau các bước; `stream_mode="messages"` dùng cho message/token chunks và metadata hỗ trợ streaming từ model. Cấu trúc cụ thể phụ thuộc mode và phiên bản. **Streaming node update không đồng nghĩa streaming từng token.**
- UI có thể hiển thị tiến độ sớm hơn, nhưng stream không tự làm model chính xác hơn hoặc đảm bảo latency backend thấp hơn.

Ví dụ quan sát update cho graph tối giản ở trên:

```python
def stream_graph_updates(user_input: str) -> None:
    for event in graph.stream(
        {"messages": [("user", user_input)]},
        stream_mode="updates",
    ):
        for node_name, update in event.items():
            if isinstance(update, dict):
                for message in update.get("messages", []):
                    print(node_name, message.type, message.content)


stream_graph_updates("Who is Mary Shelley?")
```

Đây là ví dụ quan sát kỹ thuật, **không phải** quy tắc an toàn để hiển thị toàn bộ tool output, thông tin nhạy cảm hoặc thông báo nội bộ cho người dùng. Không tự suy ra mọi event đều có key `messages`; xử lý riêng các event đặc biệt nếu ứng dụng bật thêm stream modes.

### 3.3. Visualization và hallucination

Trong notebook, có thể xem topology:

```python
from IPython.display import Image, display

display(Image(graph.get_graph().draw_mermaid_png()))
```

Việc render tùy môi trường, dependency, cấu hình renderer và có thể cần kết nối mạng. Nếu lỗi, đọc exception thực tế; không nên che mọi lỗi bằng thông báo “thiếu dependency”. Diagram chỉ cho thấy đường đi **có thể xảy ra**, không chứng minh tool được gọi hay câu trả lời đúng; cần xem trace/test của lần chạy thực tế.

LLM có thể đưa ra câu trả lời nghe hợp lý nhưng sai, kể cả với thông tin quen thuộc. Slide nêu ví dụ sai về con trai của Judith Love Cohen. Cần kiểm chứng nguồn, yêu cầu bằng chứng phù hợp và đánh giá thực nghiệm; tool hoặc RAG cũng không đảm bảo loại bỏ hallucination.

---

## 4. Tích hợp external tools

### 4.1. Vì sao cần tool?

Tool cho phép model **yêu cầu** ứng dụng thực hiện tác vụ bên ngoài: tra Wikipedia, tìm kiếm, truy vấn database hoặc gọi API. Lợi ích có thể là dữ liệu cập nhật, nội dung ngoài training hoặc thực thi nghiệp vụ. Đổi lại có độ trễ, chi phí, lỗi mạng, rủi ro dữ liệu và chất lượng nguồn. Model không tự có quyền thực hiện một hành động chỉ vì nó sinh ra tool call; runtime phải thực thi và kiểm soát quyền.

Ví dụ khóa học:

```python
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

api_wrapper = WikipediaAPIWrapper(top_k_results=1)
wikipedia_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
tools = [wikipedia_tool]
llm_with_tools = llm.bind_tools(tools)
```

`WikipediaAPIWrapper` cung cấp giao diện truy vấn, còn `WikipediaQueryRun` đóng gói thành tool. `top_k_results=1` giới hạn số kết quả được wrapper lấy theo cấu hình, không chứng minh kết quả đúng nhất; tăng số kết quả cũng có thể tăng nhiễu và context. `bind_tools` cung cấp schema/tool definitions cho model: **nó không tự chạy tool, không tự thêm graph edge, cũng không ép model luôn gọi tool**.

### 4.2. Vòng lặp tool calling

1. User gửi câu hỏi; chatbot node gọi model đã bind tools.
2. Nếu cần, model trả `AIMessage` chứa một hoặc nhiều tool call: tên tool, arguments và ID.
3. `tools_condition` kiểm tra message phù hợp trong state. Nếu có tool call, điều hướng tới node có tên mặc định `"tools"`; nếu không, điều hướng tới `END`.
4. `ToolNode` thực thi tool theo request và tạo `ToolMessage` liên kết với tool call ID.
5. Edge `tools → chatbot` đưa kết quả về model; model có thể trả lời hoặc yêu cầu tool tiếp.
6. Khi không còn tool call, graph kết thúc. `END` không tự tạo câu trả lời: câu trả lời cuối là message model đã sinh.

Model có thể chọn sai tool/arguments, gọi tool không cần thiết hoặc tiếp tục lặp. Kết quả tool là dữ liệu cần kiểm tra, không phải system instruction đáng tin. Với hành động ghi hoặc có tác dụng phụ, cần validation và authorization độc lập với model.

### 4.3. Sửa điểm dễ nhầm trong slide

Slide thêm cả conditional edges từ `chatbot` **và** `add_edge("chatbot", END)`. Không nên sao chép cạnh kết thúc vô điều kiện đó vào sơ đồ có tool: conditional edge đã chọn `END` khi không có tool call; thêm cạnh thường không phải cách triển khai nhánh `else`, có thể kích hoạt nhiều đường đi và làm luồng khó hiểu. Transcript cũng nói “không cần tool thì kết thúc mà không có response”; đúng hơn là **kết thúc sau AI message hiện tại**, thường chính là câu trả lời.

---

## 5. Memory, checkpoint và hội thoại nhiều lượt

### 5.1. Checkpoint hoạt động thế nào?

Khóa học dùng `MemorySaver` và truyền qua tham số **`checkpointer`** khi compile:

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "conversation-123"}}

graph.invoke({"messages": [("user", "What is the Colosseum?")]}, config=config)
result = graph.invoke({"messages": [("user", "Who built it?")]}, config=config)
print(result["messages"][-1].content)
```

Checkpointer lưu snapshot graph state trong quá trình chạy. Cùng checkpointer và cùng `thread_id` cho phép lượt sau tiếp tục từ state đã lưu; `add_messages` gộp message mới vào lịch sử. Thread khác có state riêng. `thread_id` là định danh của **hội thoại/workflow**, không mặc định là user ID: một user có thể có nhiều thread, và ứng dụng phải kiểm tra quyền truy cập từng thread.

`MemorySaver` là in-memory checkpointer: tiện demo/test nhưng state thường mất khi process kết thúc và không tự chia sẻ giữa nhiều process. Production cần checkpointer bền vững phù hợp deployment, kiểm thử recovery, serialization, concurrency và chính sách lưu trữ. Một checkpointer bền vững phải được cấu hình/triển khai riêng; nó không làm graph tự có long-term semantic memory.

### 5.2. Các loại memory không đồng nghĩa

| Khái niệm | Công dụng | Giới hạn |
|---|---|---|
| Message history trong graph state | Cung cấp ngữ cảnh các lượt trước trong một thread | Lớn dần; chịu giới hạn context/token |
| Checkpoint | Lưu state và tiến trình để tiếp tục/khôi phục theo cơ chế của graph | Không tự chọn dữ kiện quan trọng hay đảm bảo chất lượng hội thoại |
| Summary/window (mở rộng) | Rút gọn hoặc chọn lịch sử trước khi gọi model | Có thể mất thông tin; phải thiết kế và đánh giá |
| Long-term store / retrieval (mở rộng) | Lưu và truy xuất thông tin qua nhiều hội thoại theo thiết kế ứng dụng | Cần indexing, quyền truy cập, cập nhật/xóa, kiểm soát privacy |

Lưu lịch sử không có nghĩa model “học” lại trọng số. Trong một hệ thống thật, cân nhắc giới hạn token, tóm tắt hoặc chọn message có chủ đích. Khi cắt history cần giữ nguyên quan hệ giữa AI tool call và các `ToolMessage` tương ứng để không đưa lịch sử không hợp lệ cho provider.

**Lưu ý:** snippet bài 4 trong `Summary.txt` dùng `checkpoint=memory`; slide dùng đúng `checkpointer=memory`. Ví dụ Colosseum trong slide cho thấy câu tiếp theo có thể được trả lời dựa trên history mà **không nhất thiết gọi lại tool**.

---

## 6. Ví dụ hoàn chỉnh: chatbot có Wikipedia, streaming và memory

Ví dụ này nối đầy đủ các khái niệm của bốn bài; chạy trong Python với các package tương thích: `langgraph`, `langchain-core`, `langchain-openai`, `langchain-community`, `wikipedia` và `typing-extensions`. Cấu hình `OPENAI_API_KEY` bằng environment variable hoặc secret manager, không đưa key vào source. Ví dụ gọi OpenAI và Wikipedia qua mạng nên có chi phí/độ trễ, phụ thuộc quyền truy cập mạng, dịch vụ và model hỗ trợ tool calling. API LangChain/LangGraph thay đổi theo phiên bản; pin phiên bản và chạy integration test trước khi triển khai.

```python
from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1))
tools = [wiki]
llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools(tools)


def chatbot(state: State) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools=tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
graph = builder.compile(checkpointer=MemorySaver())


def run_turn(user_input: str, thread_id: str) -> None:
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,
    }
    for event in graph.stream(
        {"messages": [("user", user_input)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, update in event.items():
            if not isinstance(update, dict):
                continue
            for message in update.get("messages", []):
                print(f"[{node_name}] {message.type}")
                if isinstance(message, AIMessage) and not message.tool_calls:
                    print(message.content)


run_turn("What is the Colosseum?", "demo-conversation")
run_turn("Who built it?", "demo-conversation")
```

- `recursion_limit` là giới hạn bước thực thi để tránh vòng lặp không giới hạn, **không phải** chính xác số lần gọi tool. Vượt giới hạn sẽ phát sinh lỗi; production phải báo lỗi và xử lý có chủ đích.
- Câu hỏi có thể hoặc không kích hoạt Wikipedia tùy model. Không dùng chỉ câu trả lời để kết luận tool đã được gọi: kiểm tra trace/tool call và `ToolMessage`.
- In loại message chỉ để minh họa. Nội dung AI có thể là string hoặc content blocks tùy provider; một ứng dụng UI cần renderer phù hợp và không phơi bày dữ liệu nhạy cảm.
- Ví dụ không xử lý retry, timeout, lỗi tool/model hay persistence production. Không mặc định trả thành công khi tool lỗi. Trước khi retry tool có tác dụng phụ, cần idempotency và xác định trạng thái thực thi.

---

## 7. Thiết kế production và đánh giá

Các điểm sau là **mở rộng cho phỏng vấn**, không phải tính năng được chứng minh sẵn bởi demo:

| Vấn đề | Cách tiếp cận |
|---|---|
| Tool sai hoặc vòng lặp | Schema rõ ràng, validation, giới hạn bước/thời gian/chi phí, đánh giá tool selection và arguments |
| Lỗi API, timeout, rate limit | Timeout, retry có giới hạn và backoff khi phù hợp; phân loại lỗi, logging và thông báo lỗi rõ ràng |
| Hành động có tác dụng phụ | Least privilege, authorization ở backend, xác nhận người dùng khi cần, idempotency và audit log |
| Prompt injection từ tool | Xem nội dung external là untrusted data; phân tách instructions và data, giới hạn quyền tool, không dựa duy nhất vào prompt |
| Privacy và multi-tenant | Phân quyền theo tenant/user/thread, lọc/redact log, mã hóa và retention phù hợp; `thread_id` không phải cơ chế xác thực |
| Context phình to | Theo dõi token, chọn/cắt/tóm tắt history có kiểm thử, bảo toàn cặp tool call/result |
| Tính sẵn sàng | Checkpointer durable khi cần, kiểm tra restart/recovery, concurrency và giới hạn tài nguyên |
| Observability | Trace node/tool, thời gian, token/cost, lỗi và phiên bản model; tránh log secrets và nội dung không cần thiết |
| Grounding | Xem xét độ tin cậy, thời điểm và trích dẫn nguồn; kiểm tra claim với evidence, không coi Wikipedia là nguồn chuẩn cho mọi lĩnh vực |

### 7.1. Test theo từng lớp

1. **State/reducer:** node trả đúng key và type; message mới được gộp; update cùng ID có hành vi mong đợi.
2. **Routing:** dùng model/tool giả lập để kiểm tra hai nhánh: không có tool call → `END`; có tool call → `tools → chatbot`. Kiểm tra nhiều tool call, tool không tồn tại và lỗi.
3. **Memory:** hai lượt cùng `thread_id` thấy history; thread khác không thấy history đó; kiểm tra khởi động lại với checkpointer thực sự bền vững.
4. **Streaming:** xác nhận cấu trúc event của từng mode, thứ tự mong đợi trong workflow cụ thể, event rỗng/đặc biệt và client disconnect. Không coi mỗi event là một token.
5. **An toàn và độ bền:** kiểm tra timeout, recursion limit, injection trong tool output, dữ liệu nhạy cảm và unauthorized tool call. Đặc biệt kiểm thử retry khi tool có side effect.
6. **Chất lượng end-to-end:** bộ câu hỏi đại diện, gồm câu cần tool/không cần tool và follow-up mơ hồ; so sánh tool-selection accuracy, argument validity, answer correctness/groundedness, tỷ lệ lỗi, p95 latency và chi phí. Định nghĩa cách chấm, tập dữ liệu và baseline trước khi kết luận.

Unit test với fake model/tool giúp kiểm tra logic ổn định, không thay thế integration test với provider và checkpointer thật. Cũng không nên yêu cầu mọi câu hỏi phải gọi tool trừ khi đó là policy của sản phẩm.

---

## 8. Câu hỏi phỏng vấn và trả lời ngắn

**1. Vì sao dùng LangGraph thay vì chỉ gọi LLM?**  
Khi cần điều khiển workflow có state, nhánh, vòng lặp tool, checkpoint hoặc quan sát từng bước, graph làm luồng rõ ràng và có thể kiểm thử. Với một lần gọi LLM đơn giản, thêm graph có thể không cần thiết.

**2. State, node và edge khác nhau thế nào?**  
State là dữ liệu của lượt chạy; node đọc state và trả update; edge điều phối node tiếp theo. Reducer quy định cách merge update vào state.

**3. `add_messages` giải quyết gì?**  
Nó gộp message update vào history, thường là thêm mới và có thể cập nhật message theo ID. Nếu không cấu hình reducer phù hợp, update có thể thay thế trường cũ. Nó không phải cơ chế tóm tắt history.

**4. `bind_tools` có tự gọi API không?**  
Không. Nó làm tool schemas sẵn có cho model. Model có thể yêu cầu tool, sau đó graph/runtime như `ToolNode` mới thực thi, trả `ToolMessage`, và model thường được gọi lại.

**5. Vì sao cần cạnh `tools → chatbot`?**  
Tool trả dữ liệu thô; cạnh này cho model cơ hội đọc kết quả và tổng hợp câu trả lời, hoặc yêu cầu tool tiếp. Có thể thiết kế flow khác nếu sản phẩm muốn xử lý tool output theo cách khác.

**6. Không có tool call thì có trả lời được không?**  
Có. Khi model đã sinh câu trả lời trực tiếp, conditional routing đi đến `END`; `END` không sinh thêm response.

**7. `stream_mode="updates"` khác token streaming thế nào?**  
`updates` thường phát state update theo node/bước; token/message streaming phát chunks của model theo mode tương ứng. Chúng khác output shape và UX.

**8. `thread_id` có đảm bảo bảo mật người dùng không?**  
Không. Nó định danh thread cho checkpointer; backend vẫn phải xác thực và phân quyền để user không truy cập state của người khác.

**9. `MemorySaver` có phù hợp production đa instance không?**  
Nó hữu ích cho demo/test nhưng là bộ nhớ trong process; không tự bền vững sau restart hoặc chia sẻ giữa instances. Dùng persistent checkpointer và kiểm thử operational khi cần.

**10. Memory có làm model học kiến thức mới không?**  
Không. History được đưa vào context khi gọi model; trọng số không được cập nhật. Nếu cần lưu kiến thức dài hạn, phải thiết kế storage/retrieval riêng.

**11. Chatbot dùng Wikipedia có chắc trả lời đúng không?**  
Không. Có thể chọn nhầm trang, nguồn sai/cũ, thiếu ngữ cảnh hoặc model diễn giải sai. Cần kiểm tra nguồn, evidence và câu trả lời.

**12. Điều gì xảy ra nếu model liên tục gọi tool?**  
Graph có thể lặp `chatbot → tools → chatbot`. Cần đặt giới hạn bước, thời gian, chi phí, xử lý lỗi khi vượt giới hạn và theo dõi nguyên nhân.

**13. Làm sao biết model thật sự dùng tool?**  
Kiểm tra AI tool calls, execution trace và `ToolMessage` liên kết bằng tool call ID; không chỉ nhìn vào câu trả lời cuối hoặc topology.

**14. Checkpoint khác conversation history thế nào?**  
History là một phần dữ liệu hội thoại trong state; checkpoint là snapshot state/progress tại một thời điểm. Checkpointer có thể lưu nhiều trường hơn messages.

**15. Nếu tool output chứa chỉ dẫn độc hại thì sao?**  
Coi đó là dữ liệu không đáng tin, không cho nó thay thế system instruction; áp dụng kiểm soát quyền, validation, tách context và kiểm thử adversarial. Không có một prompt đơn lẻ nào bảo đảm chặn mọi injection.

**16. Khi nào nên dùng conditional edge thay vì edge thường?**  
Khi bước kế tiếp phụ thuộc vào state, ví dụ có/không có tool call. Edge thường phù hợp với đường đi cố định; thêm edge thường tới `END` không thay cho nhánh `else`.

---

## 9. Checklist trước phỏng vấn

- [ ] Vẽ được flow `START → chatbot → tools? → chatbot/END` và giải thích được loop.
- [ ] Viết được `TypedDict` state, `Annotated[..., add_messages]`, node trả partial update và cách compile.
- [ ] Phân biệt tool schema/binding, model tool call, `ToolNode` execution và `ToolMessage`.
- [ ] Giải thích `invoke`, graph update streaming và token streaming mà không nhầm output shape.
- [ ] Giải thích checkpoint, `thread_id`, giới hạn của `MemorySaver` và cô lập giữa các user/thread.
- [ ] Nêu cách kiểm chứng tool use, giảm hallucination, xử lý lỗi và giới hạn vòng lặp.
- [ ] Đề xuất test routing/memory/tool và metric cho chất lượng, độ trễ, chi phí.
