# Build Dynamic Chat Agents — Ôn phỏng vấn AI Engineer

## 1. Phạm vi và bản đồ kiến thức

Tài liệu tổng hợp ba bài trong thư mục, tập trung vào **multi-tool agent**, **điều khiển luồng bằng LangGraph**, **memory** và **streaming**. Phần thiết kế production, kiểm thử và câu hỏi phỏng vấn là mở rộng để ôn tập, không nên nhầm với nội dung nguyên văn của khóa học.

| Bài | Tài liệu gốc | Nội dung chính |
|---|---|---|
| 1. Defining multiple tools | [Summary](<1.Defining multiple tools/Summary.txt>), [Transcript](<1.Defining multiple tools/Transcript.txt>), [slide](<1.Defining multiple tools/chapter3.pdf>) | Tool tra cứu lịch sử bằng LLM, palindrome bằng Python, Wikipedia, `ToolNode`, `bind_tools` |
| 2. Defining nodes and edges | [Summary](<2.Defining nodes and edges for flexible function calling/Summary.txt>), [Transcript](<2.Defining nodes and edges for flexible function calling/Transcript.txt>), [slide](<2.Defining nodes and edges for flexible function calling/chapter3 (1).pdf>) | `MessagesState`, node, conditional edge, vòng lặp gọi tool, checkpointer |
| 3. Organize chatbot outputs with memory | [Summary](<3.Organize chatbot outputs with memory/Summary.txt>), [Transcript](<3.Organize chatbot outputs with memory/Transcript.txt>), [slide](<3.Organize chatbot outputs with memory/chapter3.pdf>) | Stream output, phân biệt message, multi-turn và follow-up |

Ba file PDF có cùng nội dung theo SHA-256: một bộ slide gồm 40 trang, bao gồm cả phần tổng kết khóa. Bài học dùng ví dụ chatbot giáo dục. Đây là **tool-using agent**, không mặc nhiên là RAG: tool Wikipedia có thể truy xuất thông tin bên ngoài nhưng bản thân chương không xây dựng pipeline indexing, vector store và retrieval RAG hoàn chỉnh.

### Câu trả lời phỏng vấn trong 30 giây

> Tôi khai báo các tool với tên, mô tả và input schema rõ ràng, bind chúng vào model và cung cấp cùng bộ tool cho `ToolNode`. Graph bắt đầu bằng node model; nếu `AIMessage` có `tool_calls` thì route sang node thực thi tool, lưu `ToolMessage` rồi gọi lại model. Nếu không có tool call, graph kết thúc lượt. Checkpointer cùng `thread_id` giữ state qua nhiều lượt; khi stream, tôi phân biệt token model, message tool và câu trả lời cuối. Trong production tôi bổ sung giới hạn vòng lặp, timeout, kiểm soát quyền, xác thực dữ liệu, đánh giá chất lượng và lưu state bền vững.

```text
                         AIMessage có tool_calls
START -> chatbot/model ---------------------------> tools/ToolNode
             ^                                           |
             |            ToolMessage(s)                 |
             +-------------------------------------------+
             |
             +-- AIMessage không có tool_calls --> END

Mỗi lượt: input messages -> graph; checkpointer + thread_id -> state cho lượt tiếp theo
```

`END` kết thúc **lần chạy graph hiện tại**, không xóa lịch sử hay cấm tiếp tục hội thoại.

## 2. Multi-tool agent: bản chất và cơ chế

### 2.1. Tool là gì?

Tool là một khả năng mà ứng dụng công bố cho model thông qua **tên, mô tả và schema tham số**; phía ứng dụng định nghĩa logic thực thi. LLM dùng các thông tin này để quyết định có gọi tool nào và tạo input phù hợp. Mô tả rõ ràng giúp chọn tool tốt hơn nhưng **không bảo đảm** lựa chọn hoặc tham số luôn đúng.

| Thành phần | Vai trò | Không nên nhầm |
|---|---|---|
| `@tool` | Biến hàm thành LangChain tool; tên, type hint và docstring góp phần hình thành metadata/schema | Không tự gọi hàm chỉ vì có decorator |
| `llm.bind_tools(tools)` | Cho model biết các tool và schema được phép đề xuất | Không tự thực thi tool |
| `AIMessage.tool_calls` | Yêu cầu gọi tool có cấu trúc, thường gồm `name`, `args`, `id` | Không phải kết quả thực thi |
| `ToolNode(tools)` | Nhận tool call, chọn tool theo tên, thực thi và đưa kết quả thành tool message | Không phải node model; việc thực thi phụ thuộc cấu hình lỗi và phiên bản |
| `ToolMessage` | Đưa kết quả/lỗi tool trở lại lịch sử, có `tool_call_id` liên kết với yêu cầu | Không phải câu trả lời cuối của model |
| Conditional edge | Điều hướng dựa trên state, ví dụ có tool call hay không | Không quyết định nội dung bằng cách tìm từ khóa trong câu trả lời |

Luồng một lượt điển hình:

1. Người dùng gửi `HumanMessage`.
2. Model đã bind tool nhận lịch sử. Nó có thể trả lời ngay hoặc trả `AIMessage` với một hay nhiều `tool_calls`.
3. Nếu có tool call, `ToolNode` thực thi tool tương ứng với các đối số được model tạo; kết quả được thêm vào state thành một hoặc nhiều `ToolMessage`.
4. Model nhận lại lịch sử **bao gồm tool call và tool result**, rồi sinh câu trả lời hoặc yêu cầu tool tiếp.
5. Khi message model không có tool call, graph kết thúc lượt.

Nhiều tool call trong một `AIMessage` là có thể; không được mặc định chỉ có `tool_calls[0]`. Tùy runtime/cấu hình, các tool call độc lập có thể được xử lý đồng thời; phải thiết kế side effect và concurrency cho an toàn. LLM có thể quyết định không dùng tool, chọn sai tool hoặc gọi lặp: schema và graph không thay thế kiểm thử.

### 2.2. Ba tool trong bài

| Tool | Đầu vào | Thực hiện | Đặc điểm |
|---|---|---|---|
| `date_checker` | Ngày dạng chuỗi tự nhiên | Gọi LLM khác hoặc cùng LLM để sinh các sự kiện | Linh hoạt nhưng **không thực sự tra cứu**, không đảm bảo sự kiện đúng, không có nguồn hoặc dữ liệu mới |
| `check_palindrome` | Từ/cụm từ | Chuẩn hóa rồi so sánh chuỗi với chuỗi đảo | Logic xác định, rẻ và dễ unit test |
| `wikipedia_tool` | Truy vấn tìm kiếm | Truy cập Wikipedia qua wrapper/tool | Dựa vào nguồn bên ngoài; có độ trễ, lỗi mạng, nội dung không đáng tin tuyệt đối |

Tool dùng LLM vẫn có thể hữu ích để diễn giải ngày hay định dạng kết quả. Tuy nhiên, gọi nó là “retrieval” là không chính xác nếu không truy cập nguồn. Với câu hỏi lịch sử cần độ tin cậy, dùng nguồn/cơ sở dữ liệu có thể kiểm chứng, trả kèm trích dẫn và xác định năm, timezone/phạm vi ngày khi cần. Ví dụ slide “12 April 1955” liên quan việc công bố kết quả vaccine bại liệt của Salk; không suy rộng từ một ví dụ thành bảo đảm về độ đúng của LLM.

### 2.3. Thiết kế palindrome và edge case

Theo bài học, loại ký tự không thỏa `isalnum()`, chuyển lowercase, rồi so sánh `cleaned == cleaned[::-1]`. Ví dụ `Stella won no wallets` trở thành `stellawonnowallets`, là palindrome.

Những quyết định cần nêu rõ:

- Input chỉ chứa dấu câu/khoảng trắng sẽ có `cleaned == ""`; Python coi chuỗi rỗng bằng chuỗi đảo của nó. Không nên mặc định báo palindrome cho người dùng: ví dụ dưới đây báo input không hợp lệ.
- `isalnum()` hỗ trợ nhiều ký tự Unicode, nhưng `.lower()` và so sánh theo code point không giải quyết đầy đủ chuẩn hóa Unicode, grapheme cluster hoặc quy tắc ngôn ngữ. Nếu cần hỗ trợ đa ngôn ngữ phải quy định normalization, case folding, dấu và cách xử lý grapheme rồi kiểm thử.
- Với tool có side effect hoặc input có cấu trúc phức tạp, thêm validation và policy ở backend; type hint/schema mà model thấy không phải ranh giới bảo mật.

## 3. LangGraph: state, node, edge và vòng lặp

### 3.1. State

`MessagesState` là state dựng sẵn với khóa `messages` và reducer cho message. Node trả **phần cập nhật state**, ví dụ `{"messages": [response]}`, thay vì tự truyền một chuỗi trần làm toàn bộ state. Reducer bổ sung/cập nhật message theo ID; không nên hiểu đơn giản mọi update luôn nối vô điều kiện.

Các message quan trọng:

- `HumanMessage`: yêu cầu người dùng.
- `AIMessage`: đầu ra model, có thể là văn bản, yêu cầu tool, hoặc cả hai.
- `ToolMessage`: output của một tool, gắn với ID của tool call.
- `SystemMessage`: hướng dẫn hệ thống; tùy thiết kế có thể được đưa vào đầu danh sách khi gọi model.

Không giả định toàn bộ nội dung message luôn là string: một số model cung cấp content blocks đa phương thức hoặc metadata. Khi hiển thị và ghi log, xử lý theo định dạng model và yêu cầu sản phẩm.

### 3.2. Nodes và edges

- **`chatbot` node:** gọi `model_with_tools.invoke(state["messages"])`, trả về model response trong `messages`.
- **`tools` node:** `ToolNode` thực thi các tool calls và trả về kết quả dưới dạng messages.
- **`START -> chatbot`:** bắt đầu một lượt bằng model.
- **Conditional edge `chatbot -> tools` hoặc `END`:** dựa trên `tool_calls` của `AIMessage` cuối.
- **`tools -> chatbot`:** cho model đọc kết quả tool và tiếp tục.

`should_continue` nên kiểm tra thuộc tính `tool_calls`, không tìm chữ `"wikipedia"` trong nội dung: không phải mọi tool đều là Wikipedia, và văn bản chứa tên tool không có nghĩa model yêu cầu gọi tool. `tools_condition` là helper có sẵn trong một số phiên bản LangGraph; tự định nghĩa điều kiện cũng được nếu giữ đúng contract và mapping.

### 3.3. Chống vòng lặp vô hạn

Model có thể liên tục gọi tool. Dùng `recursion_limit` như một **giới hạn số graph steps**, không phải số lượt hội thoại hay chính xác số lần gọi tool. Khi vượt giới hạn, lần chạy có thể phát sinh `GraphRecursionError`; cần thông báo lỗi phù hợp, không trả lời thành công giả.

Production có thể cần thêm giới hạn tool calls thực tế, deadline tổng, timeout riêng cho từng tool, chính sách retry có giới hạn và điều kiện dừng theo nghiệp vụ. Retry đối với tool có side effect cần idempotency key/cơ chế chống thực hiện lặp.

## 4. Ví dụ end-to-end: ba tool, graph và memory

Đây là ví dụ minh họa chỉnh lý từ ý tưởng bài học, không chép nguyên slide. Cần môi trường Python với các package tương thích `langchain-core`, `langchain-openai`, `langchain-community`, `langgraph` và `wikipedia`; cấu hình `OPENAI_API_KEY` cho model hỗ trợ tool calling, cùng kết nối mạng cho OpenAI/Wikipedia. Tên model, import và API có thể thay đổi theo phiên bản; khóa phiên bản và chạy integration test trong dự án thực tế. Không chạy ví dụ nếu chưa được phép gửi truy vấn sang dịch vụ ngoài.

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
def date_checker(date: str) -> str:
    """Generate tentative historical events for a date; not a verified lookup."""
    answer = llm.invoke([
        SystemMessage(content=(
            "Give historical events for the date supplied. "
            "State uncertainty. Do not invent citations."
        )),
        HumanMessage(content=date),
    ])
    if not isinstance(answer.content, str):
        raise TypeError("Expected text content from the history model")
    return answer.content


@tool
def check_palindrome(text: str) -> str:
    """Check whether text is a palindrome, ignoring case and non-alphanumeric characters."""
    cleaned = "".join(char.lower() for char in text if char.isalnum())
    if not cleaned:
        return "Invalid input: provide at least one alphanumeric character."
    if cleaned == cleaned[::-1]:
        return f"{text!r} is a palindrome."
    return f"{text!r} is not a palindrome."


wikipedia_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
tools = [wikipedia_tool, date_checker, check_palindrome]
model_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)


def call_model(state: MessagesState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: MessagesState):
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage):
        raise TypeError("Expected an AIMessage from the chatbot node")
    return "tools" if last_message.tool_calls else END


workflow = StateGraph(MessagesState)
workflow.add_node("chatbot", call_model)
workflow.add_node("tools", tool_node)
workflow.add_edge(START, "chatbot")
workflow.add_conditional_edges("chatbot", should_continue, ["tools", END])
workflow.add_edge("tools", "chatbot")

app = workflow.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "interview-demo"}, "recursion_limit": 20}


def ask(query: str, config: dict) -> str:
    state = app.invoke({"messages": [HumanMessage(content=query)]}, config=config)
    final = state["messages"][-1]
    if not isinstance(final, AIMessage) or final.tool_calls:
        raise RuntimeError("Graph did not end with a final AI message")
    if not isinstance(final.content, str):
        raise TypeError("Expected a text final answer")
    return final.content


print(ask("Is 'Stella won no wallets' a palindrome?", config))
print(ask("How about 'palladium stadium'?", config))
print(ask("What happened on April 12, 1955?", config))
print(ask("Use Wikipedia to find information about Yuri Gagarin.", config))
```

Điểm cần hiểu:

1. Cùng danh sách `tools` được bind vào model và cung cấp cho `ToolNode`; nếu lệch tên/schema, model có thể yêu cầu tool mà executor không có.
2. `date_checker` có thêm một lần gọi LLM nên tăng latency/cost; không có nguồn bên ngoài. Tool này và Wikipedia có thể chồng lấn chức năng; mô tả/routing cần làm rõ để giảm chọn sai. Ví dụ không ép tool choice, vì vậy không bảo đảm từng câu luôn gọi đúng tool mong muốn.
3. Không nuốt exception trong `date_checker`. Hành vi chuyển một số lỗi tool thành `ToolMessage` hay phát sinh exception tùy cấu hình `ToolNode`/phiên bản; phải kiểm thử cụ thể. Model cần thông báo thất bại thay vì tự bịa kết quả, và ứng dụng phải quan sát lỗi.
4. `ask()` dùng `invoke`, trả final message sau khi graph kết thúc; không in kết quả trung gian. Nếu provider trả content blocks, cần adapter thay vì ép `str` một cách mù quáng.
5. Để bắt buộc dùng nguồn tin cậy, không chỉ dựa vào prompt: dùng policy/routing có kiểm soát, xác minh tool result và thiết kế fail-closed khi không có nguồn.

## 5. Memory và multi-turn

### 5.1. Checkpointer và thread

`MemorySaver` là checkpointer trong bộ nhớ của process. Khi compile graph với `checkpointer=...`, state được checkpoint trong quá trình graph chạy. `config={"configurable": {"thread_id": "..."}}` cho biết hội thoại nào được khôi phục khi gọi tiếp.

```text
thread A, lượt 1: "Is 'level' a palindrome?"
thread A, lượt 2: "How about 'radar'?"   -> có thể dùng context trước
thread B, lượt 1: "How about 'radar'?"   -> không có context của A
```

Phân biệt:

| Khái niệm | Ý nghĩa |
|---|---|
| State | Dữ liệu graph đang xử lý, ở đây chủ yếu là messages |
| Checkpoint | Snapshot state tại các bước chạy để khôi phục/tiếp tục theo khả năng checkpointer |
| Thread ID | Khóa định danh chuỗi checkpoint/hội thoại, không tự xác thực người dùng |
| Short-term conversation memory | Lịch sử/state trong thread |
| Long-term memory/store | Dữ liệu lâu dài chia sẻ theo phạm vi và chính sách ứng dụng; không tự có chỉ vì bật `MemorySaver` |

`MemorySaver` không bền vững qua restart/process khác và không phù hợp làm persistent storage production. Sử dụng checkpointer bền vững được LangGraph hỗ trợ, kết nối/lifecycle đúng cách và thiết lập TTL, backup, bảo vệ dữ liệu. Kiểm tra API của phiên bản đang dùng.

Cùng `thread_id` mới truy cập cùng lịch sử tương ứng trong cùng checkpointer. Dùng thread khác cho cuộc trò chuyện độc lập; không dùng một ID cố định toàn cục cho mọi user. Backend phải xác thực, phân quyền thread theo tenant/user; ID khó đoán không thay thế authorization. Nếu nhiều request cùng ghi một thread, cần chiến lược đồng bộ hoặc kiểm soát xung đột theo backend.

### 5.2. Context và giới hạn

Lịch sử không có nghĩa model “nhớ hoàn hảo”: model chỉ thấy những message thực sự được truyền vào và bị giới hạn context window. Có thể **trim hoặc summarize** lịch sử theo token budget, giữ system instruction, thông tin thiết yếu và nhóm tool-call/tool-result hợp lệ. Không xóa tùy tiện một nửa cặp tool call/result vì có thể làm hỏng protocol của provider. Đánh giá việc tóm tắt có làm mất thông tin quan trọng; định nghĩa chính sách dữ liệu nhạy cảm, xóa và retention.

Follow-up mơ hồ cũng không luôn có một ý đúng. Ví dụ sau nhiều chủ đề lịch sử và palindrome, câu “What about this one?” có thể thiếu đối tượng; agent nên hỏi làm rõ thay vì đoán từ lịch sử.

## 6. Stream output và phân biệt các loại message

### 6.1. `messages` stream

Theo slide, `app.stream(..., stream_mode="messages")` cho các cặp `(message_chunk, metadata)`; chunk thường là `AIMessageChunk` cho token model, metadata có thể chứa `langgraph_node`. Tùy phiên bản/integration, luồng còn có message từ tool. Đây là event stream, không phải một danh sách câu trả lời cuối hoàn chỉnh.

Ví dụ chỉ hiển thị **text chunk từ chatbot node**, không in `ToolMessage`:

```python
from langchain_core.messages import AIMessageChunk, HumanMessage


def stream_model_text(query: str, config: dict) -> None:
    inputs = {"messages": [HumanMessage(content=query)]}
    for chunk, metadata in app.stream(inputs, config=config, stream_mode="messages"):
        if (
            metadata.get("langgraph_node") == "chatbot"
            and isinstance(chunk, AIMessageChunk)
            and isinstance(chunk.content, str)
            and chunk.content
        ):
            print(chunk.content, end="", flush=True)
    print()
```

- Hàm trên stream **mọi text phát ra bởi chatbot node**, bao gồm text trước tool call nếu model phát ra; không bảo đảm chỉ có final answer. Tool-call chunks có thể có nội dung rỗng. Content blocks cần xử lý riêng.
- Không nên ghép cả tool output lẫn câu trả lời model rồi gọi tất cả là “final answer”; như vậy có thể lặp nội dung và lộ dữ liệu tool nội bộ.
- `not isinstance(msg, HumanMessage)` không đủ để chỉ lấy câu trả lời chatbot: `ToolMessage` cũng không phải `HumanMessage`.
- Nếu cần **chỉ final answer**, dùng `app.invoke()` và lấy final `AIMessage` sau khi graph hoàn tất như ví dụ trên, hoặc thiết kế protocol stream có event/chỉ thị final rõ ràng. Không thể luôn biết một token sớm có thuộc câu trả lời cuối hay không trước khi model hoàn tất và route.
- Token streaming giúp giảm thời gian tới token đầu, không nhất thiết giảm tổng thời gian. Nếu mạng/tool lỗi giữa stream, UI phải thể hiện lỗi hoặc output chưa hoàn chỉnh.

`stream_mode="updates"` hữu ích để quan sát update theo node; `values` thường cung cấp state sau bước. Event shape và metadata cần kiểm tra theo phiên bản, đặc biệt khi dùng subgraph hoặc provider khác.

## 7. Các điểm cần sửa khi đọc slide/summary

Các lỗi này quan trọng khi giải thích trong interview hoặc chuyển ví dụ sang code:

1. **Slide trang 18** lấy `last_message.tool_calls[0]["response"]` và tạo `AIMessage`. Tool call thông thường là yêu cầu gồm tên/args/id, không có sẵn `response`. Hơn nữa sau `ToolNode`, message cuối thường là `ToolMessage`, và không nên bỏ qua những call khác. Hãy để `ToolNode` thực thi, rồi node model gọi model với toàn bộ messages.
2. **Summary bài 2** dùng `state.messages[-1]` và tìm `"wikipedia"` trong last message. Với `MessagesState` như slide, truy cập `state["messages"]` và kiểm tra `AIMessage.tool_calls`; tìm chuỗi không phải cơ chế định tuyến tổng quát.
3. **Summary bài 3** dùng `{"content": HumanMessage(...)}`, `{"session": 1}` và coi event stream là một message. Slide trang 28 thể hiện chính xác hơn: `{"messages": [HumanMessage(...)]}`, `{"configurable": {"thread_id": "1"}}` và unpack `(msg, metadata)`.
4. **Transcript bài 3** diễn giải bộ lọc `msg.content`/`HumanMessage` thiếu chính xác; slide lọc `isinstance(msg, HumanMessage)`, nhưng vẫn chưa loại tool output và không bảo đảm final-only.
5. **Slide trang 31** ghi câu hỏi `22 November 1963` nhưng câu trả lời lại nói `10 December 1948`; ví dụ không nhất quán, không dùng làm bằng chứng memory hoạt động đúng.
6. **Tool lịch sử** trong slide chỉ gọi LLM. Không đánh đồng phản hồi sinh ra với truy vấn có nguồn xác thực. `except Exception` trả chuỗi lỗi như trong slide cũng có nguy cơ che lỗi vận hành hoặc lộ chi tiết exception; nên phân loại/log an toàn và cho người dùng biết thất bại.

## 8. Kiểm thử và đánh giá

### 8.1. Ma trận test tối thiểu

| Tình huống | Kỳ vọng cần kiểm tra |
|---|---|
| `"level"`, `"Stella won no wallets"` | Palindrome; có thể test logic tool độc lập, không cần LLM |
| `"palladium stadium"` | Không palindrome |
| `"!!!"` hoặc chuỗi rỗng | Báo input không hợp lệ theo policy, không trả `True` do chuỗi rỗng |
| Unicode có dấu/ký tự tổ hợp | Kết quả đúng theo đặc tả normalization đã chọn |
| Model trả lời trực tiếp | Đi từ `chatbot` tới `END`, không thực thi tool |
| Một tool call | Tên/args đúng; có `ToolMessage` tương ứng; model nhận kết quả và tạo final answer |
| Nhiều tool calls trong cùng message | Mỗi call được xử lý; ID và kết quả khớp, không chỉ lấy phần tử đầu |
| Tool lỗi/timeout | Lỗi được ghi nhận và hiển thị phù hợp; không khẳng định thành công; retry có giới hạn |
| Model gọi tool liên tục | Bị chặn theo budget/`recursion_limit`, lỗi được xử lý rõ ràng |
| Follow-up cùng thread | Tận dụng đúng ngữ cảnh đã có; không khẳng định tuyệt đối model luôn chọn đúng |
| Câu tương tự khác thread | Không đọc state thread trước; kiểm thử cả authorization |
| Stream model/tool | Không nhầm tool output với final answer; không lặp, không lộ dữ liệu nội bộ |
| Historical query | Đối chiếu bằng nguồn độc lập, xác minh trích dẫn/ngày; không chỉ kiểm tra câu trả lời trôi chảy |

Unit test tool xác định và router bằng dữ liệu giả; test integration graph với fake/stub model/tool có kiểm soát để kiểm tra vòng lặp, thứ tự message, nhiều tool calls và lỗi. Sau đó mới chạy một tập end-to-end đại diện với model/provider thật: tool choice có tính xác suất và phụ thuộc phiên bản, do đó tránh assertion cứng vào từng câu chữ.

### 8.2. Metrics nên theo dõi

- **Tool selection accuracy** và **argument correctness** trên tập đã gán nhãn; tách false positive/false negative khi cần.
- **Task success**, chất lượng final answer, groundedness/citation validity khi có nguồn; LLM trôi chảy không chứng minh tính đúng.
- Tỷ lệ lỗi/timeout/retry theo tool, số bước và số tool call mỗi lượt; tỷ lệ vượt budget.
- Latency end-to-end, time-to-first-token, p95/p99, token usage và chi phí cả model chính lẫn model trong tool.
- Chất lượng follow-up, tỷ lệ rò rỉ giữa thread/tenant, tỷ lệ context bị cắt gây mất thông tin.

Dùng trace cho graph/model/tool, log có cấu trúc và redaction dữ liệu nhạy cảm. Slide nhắc LangSmith cho debugging/evaluation và LangGraph Platform cho deployment; không bắt buộc dùng chúng, nhưng cần cơ chế quan sát và đánh giá tương đương.

## 9. Thiết kế production và bảo mật

1. **Quyền và side effects:** chỉ cấp tool tối thiểu theo người dùng/ngữ cảnh; xác thực và authorize tại backend từng lần gọi. Với hành động ghi/xóa/thanh toán, dùng xác nhận người dùng hoặc human-in-the-loop, idempotency và audit log.
2. **Không tin đầu vào và tool result:** model-generated args, nội dung Wikipedia và các nguồn ngoài có thể chứa prompt injection. Xem nội dung đó là dữ liệu, không cho nó thay thế system instruction hay cấp thêm quyền; lọc/giới hạn và xác minh trước hành động.
3. **Lỗi và độ tin cậy:** timeout, retry có backoff cho lỗi tạm thời, budget và circuit breaker khi phù hợp. Không lộ stack trace/secrets cho model hoặc user; ghi log an toàn và phản hồi thất bại rõ ràng.
4. **Nguồn và quyền riêng tư:** date tool sinh bằng LLM không xác minh fact. Chọn nguồn đáng tin, trích dẫn/kiểm chứng; kiểm soát dữ liệu gửi tới provider ngoài, retention và xóa theo chính sách.
5. **Memory:** persistent checkpointer thích hợp, cách ly tenant, authorization thread, mã hóa và kiểm soát truy cập; context window và chi phí cần được quản lý chủ động.
6. **Tool descriptions:** mô tả khi nào nên/không nên dùng, loại input, output và hạn chế; tránh các tool chồng lấn mơ hồ. Schema chặt giúp model tạo args nhưng vẫn cần validate phía server.
7. **Quan sát:** trace theo request/thread, đo chất lượng và chi phí; tách lỗi model, routing, tool và nguồn dữ liệu để debug đúng tầng.

## 10. Câu hỏi phỏng vấn và trả lời ngắn

**1. Vì sao cần cả `bind_tools` và `ToolNode`?**  
`bind_tools` công bố schema cho model để model đề xuất tool call. `ToolNode` là executor phía ứng dụng. Chỉ bind mà không chạy executor thì không có tool result; chỉ tạo `ToolNode` mà model không biết tool thì không có lựa chọn tự động thông thường.

**2. Tool call và tool result khác gì?**  
Tool call là yêu cầu có tên, args và ID trong `AIMessage`. Tool result là `ToolMessage` sau khi thực thi, nối với call qua ID. Model cần đọc result trước khi trả lời có căn cứ.

**3. Conditional edge nên dựa vào đâu?**  
Dựa vào `tool_calls` có cấu trúc của `AIMessage` sau node model, không dựa vào việc text có chứa tên tool hay không. Có tool call thì route tới tools; không có thì kết thúc lượt.

**4. LLM chọn được nhiều tool cùng lúc không?**  
Có thể, nếu model/provider hỗ trợ và cấu hình cho phép. Phải xử lý từng call/result, đối chiếu ID và tính đến concurrency, side effects và lỗi riêng từng tool.

**5. Memory có làm model tự học kiến thức không?**  
Không. Checkpointer lưu state để các lượt sau được cấp lại context. Điều đó không cập nhật trọng số model, không tự tạo long-term knowledge store và không bảo đảm history vừa context window.

**6. Làm sao hai người dùng không đọc nhầm lịch sử?**  
Tách thread cho từng hội thoại, lưu state theo phạm vi tenant/user và kiểm tra authorization tại backend. Không dùng chung thread ID; thread ID đơn thuần không phải cơ chế phân quyền.

**7. Vì sao LLM trả lịch sử không tương đương search?**  
Nó tạo text từ mô hình mà không nhất thiết truy cập nguồn; có thể hallucinate hoặc lỗi thời. Search/retrieval cần truy cập nguồn thực, sau đó vẫn cần kiểm tra độ tin cậy và trích dẫn.

**8. Khi nào nên dùng palindrome tool thay vì để LLM tính?**  
Khi tác vụ có thuật toán xác định, tool Python cho kết quả có thể test, thường rẻ và nhất quán hơn. Vẫn phải định nghĩa quy tắc Unicode và input không hợp lệ.

**9. Tránh lặp tool call thế nào?**  
Giới hạn graph steps và tổng budget, đặt timeout và theo dõi số call; thiết kế điều kiện dừng và xử lý lỗi. Không biến failure thành success-shaped response.

**10. Vì sao lọc mọi message không phải `HumanMessage` là sai?**  
Vì tool result cũng không phải human message; các message/chunk model trước tool call cũng chưa chắc là final answer. Phân loại theo loại message, node và trạng thái workflow.

**11. `END` có xóa memory không?**  
Không. Nó kết thúc lần chạy graph; state đã checkpoint có thể được khôi phục ở lần gọi sau với cùng thread, nếu checkpointer còn dữ liệu.

**12. Tool thất bại thì model nên làm gì?**  
Nhận thông tin lỗi phù hợp, thử lại có giới hạn nếu policy cho phép, dùng phương án khác được cấp quyền hoặc thông báo không thể hoàn tất. Không bịa tool result hay tuyên bố thành công.

**13. Agent này có phải RAG không?**  
Không mặc định. Agent điều phối model và tool; RAG là kiến trúc đưa tài liệu truy xuất vào generation. Có thể dùng retriever/RAG như một tool, nhưng ví dụ ở đây không xây dựng đầy đủ pipeline RAG.

**14. Khi nào không dùng agent?**  
Khi quy trình cố định và có thể triển khai bằng code/chain xác định, agent có thể tăng latency, chi phí và độ bất định không cần thiết. Chọn graph/chain xác định nếu đủ; dùng agent khi cần quyết định linh hoạt và có kiểm soát.

## 11. Checklist trước buổi phỏng vấn

- [ ] Vẽ được vòng `START -> model -> tools -> model -> END` và nêu điều kiện route.
- [ ] Giải thích `@tool`, schema, `bind_tools`, `ToolNode`, `AIMessage`, `ToolMessage` và liên kết bằng tool-call ID.
- [ ] Phân biệt tool tính toán xác định, tool gọi LLM và tool truy xuất nguồn bên ngoài.
- [ ] Phân biệt state/checkpointer/thread ID; nêu giới hạn của `MemorySaver` và isolation/authorization.
- [ ] Giải thích streaming chunk so với tool output và final answer.
- [ ] Đề xuất unit/integration/evaluation cho tool selection, lỗi, multi-call và multi-turn.
- [ ] Nêu budget, timeout, prompt injection, side effects, kiểm chứng nguồn và observability.

**Chốt ý:** Graph điều phối, model đề xuất, tool thực thi, state lưu diễn biến, checkpointer duy trì thread; chất lượng và an toàn vẫn phụ thuộc thiết kế, nguồn dữ liệu, quyền truy cập và kiểm thử.
