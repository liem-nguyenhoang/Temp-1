# Ôn phỏng vấn AI Engineer: Chains and Agents

Tài liệu tổng hợp toàn bộ chín bài trong chương, dựa trên transcript, summary, ba bản PDF và sáu ảnh bài tập. Phần **Mở rộng phỏng vấn** là phân tích bổ sung, không phải toàn bộ đều được giảng trong khóa học.

> **Cách đọc nguồn:** Ba file PDF là cùng một bộ slide 28 trang. `Summary.txt` và `Transcript.txt` trong bài 4 không đáng tin cậy: summary lặp lại bài sequential chains, còn transcript là một bản tóm tắt có ví dụ import không khớp slide. Phần agent dưới đây ưu tiên slide và ảnh bài tập. Một số đoạn trong summary chỉ là giả mã, không phải API Python chính xác.

## 1. Bản đồ kiến thức của chương

| Bài | Kiến thức chính | Nguồn đại diện |
|---|---|---|
| 1. Sequential chains | Output bước trước làm input bước sau; LCEL, parser, ánh xạ key | [Transcript](<1.Sequential chains/Transcript.txt>), [slide, trang 1–10](<1.Sequential chains/chapter2.pdf>) |
| 2. Building prompts for sequential chains | Tạo `learning_prompt` và `time_prompt` với biến khớp nhau | [Ảnh bài tập](<2.Building prompts for sequential chains/Screenshot 2026-12-14 at 20.32.27.png>) |
| 3. Sequential chains with LCEL | Ghép hai bước tạo kế hoạch và điều chỉnh thời gian | [Ảnh bài tập](<3.Sequential chains with LCEL/Screenshot 2026-12-14 at 20.32.43.png>) |
| 4. Introduction to LangChain agents | Agent, tool, vòng lặp ReAct, LangGraph | [Slide, trang 11–17](<4.Introduction to LangChain agents/chapter2 (1).pdf>) |
| 5. ReAct agents | Kết hợp model với tool Wikipedia, lấy message cuối | [Ảnh bài tập](<5.ReAct agents/Screenshot 2026-12-14 at 20.55.27.png>) |
| 6. Custom tools for agents | Tool name, description, schema, `return_direct`, `@tool` | [Transcript](<6.Custom tools for agents/Transcript.txt>), [slide, trang 18–28](<6.Custom tools for agents/chapter2.pdf>) |
| 7. Defining a function for tool use | Lọc thông tin khách hàng trong pandas DataFrame | [Ảnh bài tập](<7.Defining a function for tool use/Screenshot 2026-12-14 at 20.57.08.png>) |
| 8. Creating custom tools | Chuyển function thành tool, xem `.args` | [Ảnh bài tập](<8.Creating custom tools/Screenshot 2026-12-14 at 20.57.42.png>) |
| 9. Integrating custom tools with agents | Đưa custom tool vào ReAct agent, đọc kết quả | [Ảnh bài tập](<9.Integrating custom tools with agents/Screenshot 2026-12-14 at 20.57.56.png>) |

### Tóm tắt trong 30 giây

- **Chain**: các thành phần được ghép thành luồng xử lý; với sequential chain, đầu ra của một bước được chuyển thành đầu vào của bước tiếp theo.
- **LCEL**: cú pháp kết hợp các runnable, thường dùng toán tử `|`; dictionary chứa các runnable giúp tạo output dictionary với các key mong muốn.
- **Agent**: hệ thống dùng model để quyết định hành động, bao gồm chọn tool và đối số dựa trên ngữ cảnh; một runtime thực thi tool rồi đưa kết quả lại cho model.
- **ReAct**: mẫu xen kẽ suy luận/ra quyết định và hành động, quan sát kết quả rồi tiếp tục hoặc trả lời.
- **Tool**: giao diện có tên, mô tả, schema input và logic thực thi. `@tool` giúp bọc Python function thành tool.
- **Điểm production**: agent không tự bảo đảm đúng, an toàn hay được phép truy cập; cần kiểm soát quyền, dữ liệu, chi phí, lỗi và đánh giá.

## 2. Sequential chains và LCEL

### 2.1. Bài toán tuần tự

Một số bài toán có các bước phụ thuộc: kết quả của bước A là dữ liệu cần cho bước B. Ví dụ trong bài học:

```text
destination = "Rome"
   -> prompt gợi ý hoạt động
   -> model
   -> danh sách hoạt động dạng text
   -> prompt lập lịch một ngày từ hoạt động đó
   -> model
   -> lịch trình
```

Ưu điểm là chia bài toán, tái sử dụng và kiểm tra từng bước. Đổi lại có nhiều lần gọi model, tăng độ trễ/chi phí; sai sót hoặc thiếu thông tin ở bước đầu có thể lan sang bước sau. Lời giải hai bước không tự bảo đảm lịch trình khả thi về khoảng cách, thời gian mở cửa hay ngày nghỉ.

**Phân biệt quan trọng:** transcript nêu ví dụ người dùng chọn hoạt động ở bước thứ hai, nhưng code slide **tự động** yêu cầu model chọn top ba. Code chỉ gọi `.invoke()` một lần với `destination`; nó không dừng để lấy lựa chọn mới. Tương tự, bài tập kế hoạch học tập điều chỉnh trong một tuần theo prompt, không tự cung cấp giao diện để người dùng sửa kế hoạch. Muốn có người dùng phê duyệt/sửa giữa hai bước, cần tách hai lượt chạy hoặc xây workflow có trạng thái và điểm dừng.

### 2.2. Ví dụ đúng theo ý tưởng slide

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

destination_prompt = PromptTemplate.from_template(
    "I am planning a trip to {destination}. Suggest activities to do there."
)
activities_prompt = PromptTemplate.from_template(
    "I have one day. Create an itinerary using your top three activities "
    "from these suggestions: {activities}"
)

seq_chain = (
    {"activities": destination_prompt | llm | StrOutputParser()}
    | activities_prompt
    | llm
    | StrOutputParser()
)

itinerary = seq_chain.invoke({"destination": "Rome"})
print(itinerary)
```

Cần cài `langchain-core`, `langchain-openai`, cấu hình `OPENAI_API_KEY`, quyền truy cập model và mạng. Ví dụ gọi API thực và có thể phát sinh chi phí. Không đưa API key vào mã nguồn hoặc repository; tên model và khả năng truy cập phụ thuộc provider.

**Dòng dữ liệu chính xác:**

| Giai đoạn | Giá trị/kiểu khái niệm |
|---|---|
| `invoke` | `{"destination": "Rome"}` |
| `destination_prompt` | Prompt value đã render từ `destination` |
| `llm` đầu | Chat model trả về `AIMessage` |
| `StrOutputParser()` đầu | Chuyển nội dung message thành text |
| `{"activities": ...}` | Tạo `{"activities": "<text gợi ý>"}` |
| `activities_prompt` | Nhận dictionary chứa đúng biến `{activities}` |
| `llm` + parser cuối | Sinh và trả về lịch trình dạng `str` |

`|` là phép **kết hợp runnable**, không phải “gọi ngay” từng bước. Lệnh `.invoke(...)` mới chạy chain. Dictionary trong ví dụ được LCEL chuyển thành một runnable ánh xạ: mỗi value được chạy với input gốc, kết quả đặt dưới key tương ứng. Nếu có nhiều nhánh độc lập, mapping có thể chạy song song; ví dụ này chỉ có một nhánh.

`activities` phải khớp placeholder `{activities}`. Nếu đặt thành `activity_list` mà không sửa prompt, bước render sẽ thiếu biến. Không nhầm dictionary khai báo runnable với dictionary input thực tế khi `.invoke()`.

`StrOutputParser` tiện cho text nhưng **không** kiểm tra factuality, định dạng lịch trình, an toàn hay đảm bảo output là JSON. Nếu bước sau cần dữ liệu có cấu trúc, dùng schema/output có cấu trúc và validate; tránh mặc định text của model luôn parse được.

### 2.3. Bài tập: kế hoạch học tập trong một tuần

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

learning_prompt = PromptTemplate.from_template(
    "Create a learning plan for this activity: {activity}."
)
time_prompt = PromptTemplate.from_template(
    "Adapt this learning plan to fit within one week:\n{learning_plan}"
)

seq_chain = (
    {"learning_plan": learning_prompt | llm | StrOutputParser()}
    | time_prompt
    | llm
    | StrOutputParser()
)

print(seq_chain.invoke({"activity": "play the harmonica"}))
```

Bước đầu tạo kế hoạch; bước hai nhận kết quả qua key `learning_plan` và rút/điều chỉnh về một tuần. `learning_prompt.invoke({"activity": "play golf"})` chỉ **render prompt**, chưa tạo kế hoạch vì chưa gọi model.

**Mở rộng phỏng vấn — giữ context:** mapping chỉ trả `learning_plan`; nếu prompt thứ hai còn cần `activity`, ngân sách hoặc thời gian rảnh, phải truyền các trường đó qua thêm một nhánh passthrough/assign hoặc đưa vào state. Đừng giả định input gốc tự tồn tại sau khi đã chuyển sang một dictionary output mới.

**Khi cần người dùng sửa ở giữa:** chạy `initial_plan = (learning_prompt | llm | StrOutputParser()).invoke(...)`, hiển thị và nhận `edited_plan` trong lượt tương tác sau, rồi gọi chain thứ hai với `{"learning_plan": edited_plan}`. Cách này khác việc một chain liền mạch tự động chạy cả hai bước.

## 3. Agent, tool và ReAct

### 3.1. Agent khác chain thế nào?

| Tiêu chí | Sequential chain cố định | Agent dùng tool |
|---|---|---|
| Luồng | Ứng dụng định nghĩa thứ tự các bước | Model đề xuất hành động tiếp theo dựa trên ngữ cảnh; runtime điều khiển thực thi |
| Công cụ | Nếu có, thường do ứng dụng định trước | Model có thể chọn tool/đối số từ tập được cấp |
| Số bước | Thường cố định hoặc theo điều kiện lập trình | Có thể biến thiên, lặp, hoặc không gọi tool |
| Kiểm thử | Dễ cô lập từng bước, luồng dễ dự đoán | Cần kiểm tra cả quyết định chọn tool, tham số, kết quả và điểm dừng |
| Phù hợp | Pipeline rõ ràng, yêu cầu ổn định/độ trễ thấp | Nhiệm vụ mở, cần chọn giữa nhiều hành động/dữ liệu |

Đây là khác biệt về **mức độ quyết định do model đảm nhiệm**, không phải phân loại tuyệt đối: chain có thể có nhánh, agent cũng có thể nằm trong workflow có các bước cố định. Chỉ dùng agent nếu tính linh hoạt đem lại giá trị so với chi phí, độ trễ và rủi ro tăng thêm.

### 3.2. ReAct: Reason + Act

ReAct là mẫu lặp giữa quyết định, hành động và quan sát:

```text
User: Thời tiết Kingston, Jamaica thế nào?
  -> model quyết định có cần tra thời tiết
  -> yêu cầu gọi Weather("Kingston, Jamaica")
  -> runtime chạy tool và nhận observation
  -> model dùng observation để trả lời, hoặc gọi tool tiếp
```

Khóa học minh họa tool trả trời nắng và 82°F; đây là **ví dụ giả định**, không phải thời tiết hiện tại. “Reason” là mô tả hành vi ra quyết định, không đồng nghĩa model luôn công khai hoặc có thể cung cấp chain-of-thought đáng tin cậy. Có thể quan sát tool call, tham số và kết quả trong trace mà không cần phụ thuộc vào suy luận nội bộ.

Các thành phần:

1. **User message** nêu mục tiêu.
2. **Model có khả năng tool calling** chọn tool được đăng ký và tạo arguments theo schema, hoặc trả lời không dùng tool.
3. **Runtime/agent framework** thực thi lời gọi tool, đưa kết quả vào message/state; model không tự chạy Python hay truy cập bên ngoài chỉ bằng cách sinh văn bản.
4. **Tool result / observation** cung cấp dữ liệu cho bước tiếp theo. Nội dung từ tool cũng có thể sai, cũ hoặc không đáng tin cậy.
5. **Điều kiện dừng**: model đưa câu trả lời cuối, hoặc runtime dừng theo giới hạn/lỗi/cơ chế kiểm soát.

### 3.3. Messages và ví dụ calculator trong slide

Slide sử dụng `langgraph==0.2.74`, `langgraph.prebuilt.create_react_agent` và `langchain_community.agent_toolkits.load_tools`; đây là **API theo môi trường khóa học**, không bảo đảm tương thích với bản thư viện mới nhất.

```python
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = load_tools(["llm-math"], llm=llm)
agent = create_react_agent(llm, tools)

result = agent.invoke({
    "messages": [("human", "What is the square root of 101?")]
})
print(result["messages"][-1].content)
```

Khóa học minh họa chuỗi message:

```text
HumanMessage("What is the square root of 101?")
AIMessage(tool_calls=[Calculator(... "sqrt(101)" ...)])
ToolMessage("Answer: 10.04987562112089")
AIMessage("The square root of 101 is approximately 10.05.")
```

Số liệu trong ví dụ là xấp xỉ: `sqrt(101) ≈ 10.0498756211`. Model có thể chọn không gọi tool; câu trả lời cuối không nhất thiết giống nguyên văn tool result. `.content` của message cuối là câu trả lời cuối trong ví dụ, không phải toàn bộ trace. Khi tích hợp thực tế, kiểm tra trạng thái/message type và lỗi thay vì giả định mọi lần chạy đều thành công với cùng cấu trúc.

**Lưu ý tương thích:** ngoài `langgraph`, ví dụ cũ cần các package integration tương thích và dependency của tool; bản slide chỉ pin LangGraph, chưa phải lockfile đầy đủ. `llm-math` có thể tự dùng thêm model/bước tính toán tùy phiên bản, không nên giả định mọi tool là một phép tính cục bộ đơn thuần. Kiểm tra tài liệu và pin toàn bộ dependency trước khi tái tạo.

### 3.4. Bài tập Wikipedia

Ảnh bài tập yêu cầu `load_tools(["wikipedia"])`, tạo agent từ `llm` và danh sách tool, sau đó đọc `result["messages"][-1].content`. Môi trường bài học đã cài thêm thư viện `wikipedia`.

```python
# API theo môi trường khóa học, dùng lại llm và create_react_agent ở trên.
wikipedia_tools = load_tools(["wikipedia"])
wikipedia_agent = create_react_agent(llm, wikipedia_tools)
result = wikipedia_agent.invoke({
    "messages": [("human", "Who was Ada Lovelace?")]
})
print(result["messages"][-1].content)
```

Truy vấn là ví dụ minh họa; tool phụ thuộc mạng/dịch vụ và dữ liệu có thể thiếu hoặc cũ. Kết quả Wikipedia không tự bảo đảm đáp án đúng; khi cần nguồn, thiết kế tool/response giữ lại URL hoặc tài liệu trích dẫn, thay vì giả định model sẽ tự sinh citation chính xác.

### 3.5. API hiện hành và LangGraph

Tài liệu LangChain hiện mô tả `langchain.agents.create_agent(model=..., tools=...)` là giao diện tạo agent và xây dựng agent trên LangGraph. Đây là hướng tham khảo cho dự án mới; **không thay import cơ học** rồi giả định mọi tham số, middleware, state và dependency của ví dụ cũ giữ nguyên. Hãy xem [tài liệu agents chính thức](https://docs.langchain.com/oss/python/langchain/agents) và tài liệu phiên bản đang dùng.

LangGraph hỗ trợ workflow/agent có state và điều khiển luồng; dùng khi cần hành vi như nhánh, vòng lặp, checkpoint/persistence hoặc human-in-the-loop, với cấu hình thích hợp. Chỉ dùng `create_react_agent` hay `create_agent` không tự chứng minh hệ thống đã có lưu trạng thái bền vững hoặc phê duyệt con người.

## 4. Custom tools

### 4.1. Tool gồm những gì?

Một tool phù hợp cho agent có:

| Thành phần | Ý nghĩa |
|---|---|
| `name` | Định danh để model/runtime chọn và gọi tool; mặc định thường là tên function |
| `description` | Giúp model biết tool làm gì và khi nào dùng; mặc định lấy từ docstring nếu cấu hình tương ứng |
| Input schema / `.args` | Tên tham số, kiểu và metadata để model tạo arguments; type hints hỗ trợ tạo schema |
| Hàm thực thi | Code chạy khi runtime gọi tool với arguments |
| `return_direct` | Khi được agent/runtime hỗ trợ, kết quả tool có thể được trả trực tiếp thay vì tiếp tục gọi model; mặc định trong ví dụ là `False` |

Description rõ ràng và schema tốt **cải thiện khả năng chọn đúng**, không thay thế validation, authorization hay bảo đảm model sẽ gọi đúng. `return_direct` là thuộc tính tool, không phải trường bắt buộc người dùng phải tự chỉ định; hành vi phụ thuộc loại agent và phiên bản.

### 4.2. Ví dụ báo cáo tài chính

```python
from langchain_core.tools import tool

@tool
def financial_report(company_name: str, revenue: int, expenses: int) -> str:
    """Generate a financial report with net income from revenue and expenses."""
    net_income = revenue - expenses
    return (
        f"Financial Report for {company_name}:\n"
        f"Revenue: ${revenue}\n"
        f"Expenses: ${expenses}\n"
        f"Net Income: ${net_income}"
    )

print(financial_report.name)
print(financial_report.description)
print(financial_report.return_direct)
print(financial_report.args)

report = financial_report.invoke({
    "company_name": "LemonadeStand",
    "revenue": 100,
    "expenses": 50,
})
print(report)
```

- Công thức minh họa: `net_income = revenue - expenses`; với 100 và 50, kết quả là 50.
- Sau `@tool`, đối tượng là tool, không còn nên giả định là Python function thông thường; dùng `.invoke()` với dictionary để thử tool trực tiếp.
- Schema từ type hints trong ví dụ có `company_name` là string và `revenue`, `expenses` là integer. Kiểu dữ liệu đúng không chứng minh số tiền hợp lệ.
- Dùng `@tool` để framework có metadata và giao diện gọi tool; decorator không cung cấp kiểm soát truy cập, audit hay đảm bảo logic nghiệp vụ.

Slide cho ví dụ doanh thu 10 triệu USD và chi phí 8 triệu USD: tool tính 2 triệu USD. Model sau đó có thể thêm dấu phân cách, diễn đạt lại hoặc làm sai giá trị. Nếu cần số liệu, định dạng hay JSON **chính xác tuyệt đối**, nên validate hoặc hiển thị dữ liệu có cấu trúc từ tool theo code ứng dụng; không chỉ tin vào câu văn cuối của model.

**Mở rộng phỏng vấn:** ví dụ dùng integer dollar và phép trừ đơn giản để dạy tool. Báo cáo thực tế cần định nghĩa rõ đơn vị, tiền tệ, kỳ kế toán, quy tắc làm tròn, validation và công thức nghiệp vụ; không mặc định phép trừ tổng quát này thay thế kế toán. Với số thập phân, cân nhắc `Decimal` hoặc đơn vị nhỏ nhất như cents.

### 4.3. Đưa tool vào agent

```python
# API theo môi trường khóa học; llm và financial_report đã định nghĩa ở trên.
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(llm, [financial_report])
result = agent.invoke({
    "messages": [(
        "human",
        "TechStack has revenue of $10,000,000 and expenses of $8,000,000. "
        "Generate a financial report.",
    )]
})
print(result["messages"][-1].content)
```

Luồng kỳ vọng là model tạo tool call với ba arguments, runtime thực thi `financial_report`, nhận `ToolMessage`, rồi model có thể tổng hợp câu trả lời. Đó là hành vi mong muốn, **không phải cam kết** sẽ xảy ra mỗi lần. Đọc trace để kiểm tra tool có được gọi và arguments có đúng.

## 5. Bài tập customer success: từ function đến agent

Bài tập cho sẵn DataFrame `customers`, yêu cầu truy vấn các dòng có cột `name` khớp tên đầu vào; ảnh dùng tên mẫu `Peak Performance Co.`. Có thể hiểu quy trình gồm ba bước:

### Bước 1: function Python

```python
# customers là pandas DataFrame được môi trường bài tập cung cấp.
def retrieve_customer_info(name: str) -> str:
    matching = customers[customers["name"] == name]
    return matching.to_string(index=False)

print(retrieve_customer_info("Peak Performance Co."))
```

Phép so sánh là exact match theo pandas; có thể trả về nhiều dòng hoặc DataFrame rỗng, không tự xử lý viết hoa/thường, tên trùng hay phân quyền. `to_string()` tạo text để minh họa; ứng dụng thật cần hợp đồng output rõ ràng và cách báo “không tìm thấy” hoặc “nhiều kết quả” cho người gọi.

### Bước 2: chuyển thành tool

```python
from langchain_core.tools import tool

@tool
def retrieve_customer_info(name: str) -> str:
    """Find customer rows whose name exactly matches the supplied name."""
    matching = customers[customers["name"] == name]
    if matching.empty:
        return "No customer found with that exact name."
    return matching.to_string(index=False)

print(retrieve_customer_info.args)
```

Ví dụ này giả định `customers` đã tồn tại và có cột `name`. Tool giữ nguyên các kết quả trùng, không giả vờ rằng tên xác định duy nhất một khách hàng. Trong sản phẩm, cần xử lý lỗi nguồn dữ liệu rõ ràng thay vì biến mọi lỗi thành “không tìm thấy”.

### Bước 3: kết nối với agent

```python
# API theo môi trường khóa học; llm và tool đã định nghĩa ở trên.
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(llm, [retrieve_customer_info])
result = agent.invoke({
    "messages": [(
        "human",
        "Find the customer information for Peak Performance Co."
    )]
})
print(result["messages"][-1].content)
```

**Mở rộng phỏng vấn — bảo mật dữ liệu:** đây là PoC, không phải code production cho dữ liệu khách hàng. Cần xác thực người dùng, kiểm tra quyền theo tenant/bản ghi ở lớp dữ liệu, chỉ trả cột cần thiết, audit và tránh log PII. Không tin vào tên khách hàng, tenant ID hay quyền do model tự sinh. Input từ người dùng, bản ghi và nội dung tool đều là dữ liệu không đáng tin; không cho nội dung đó thay đổi chính sách hệ thống.

## 6. Thiết kế, vận hành và đánh giá — mở rộng phỏng vấn

### 6.1. Khi nào chọn chain, agent hoặc workflow có state?

| Tình huống | Lựa chọn khởi đầu | Lý do |
|---|---|---|
| Tạo bản nháp rồi rút gọn theo format cố định | Sequential chain | Các bước biết trước, dễ quan sát và kiểm thử |
| Câu hỏi có thể cần tra Wikipedia, calculator hoặc không cần tool | Agent với allowlist tool | Số bước/tool phụ thuộc yêu cầu |
| Tạo kế hoạch, chờ người dùng sửa, tiếp tục sau | Workflow có state và điểm dừng, hoặc hai lượt gọi được ứng dụng điều phối | Cần lưu/khôi phục context và nhận input mới |
| Xóa dữ liệu/chuyển tiền | Workflow có policy và phê duyệt độc lập | Tác động lớn; model không nên tự cấp quyền hành động |

Đây là nguyên tắc thiết kế, không phải luật tuyệt đối. Chọn phương án đơn giản nhất đáp ứng yêu cầu; phần xác thực, phê duyệt và thực thi hành động nhạy cảm phải nằm ngoài quyết định tự do của model.

### 6.2. Failure modes và biện pháp

| Rủi ro | Ví dụ | Biện pháp |
|---|---|---|
| Sai contract giữa các bước | `learning_plan` khác `{plan}`; text không phải JSON | Kiểm tra input/output, schema và test từng bước |
| Khuếch đại lỗi | Hoạt động không tồn tại được đưa vào lịch trình | Validate dữ liệu trung gian, grounding và kiểm tra đầu ra cuối |
| Chọn sai tool/arguments | Tên khách hàng bị model sửa hoặc chọn tool sai | Description/schema rõ, validation và test decision + arguments |
| Tool lỗi/chậm | API timeout, rate limit, dữ liệu rỗng | Timeout, phân biệt not-found với lỗi; retry có backoff cho lỗi tạm thời |
| Tool có side effect chạy lặp | Retry tạo đơn hoặc gửi email hai lần | Idempotency key, kiểm tra trạng thái, không retry mù quáng |
| Prompt injection | Nội dung trang web bảo agent tiết lộ dữ liệu | Coi tool output là untrusted, phân tách chỉ dẫn/dữ liệu, giới hạn quyền và egress |
| Rò rỉ dữ liệu | Toàn bộ bảng khách hàng được gửi cho model/log | Data minimization, kiểm soát quyền, redaction và chính sách lưu giữ |
| Lặp vô hạn/chi phí tăng | Agent gọi tìm kiếm nhiều lần | Giới hạn số bước/tool calls, thời gian, token và ngân sách; báo lỗi khi vượt giới hạn |
| Model sửa output tool | Số tiền trong câu trả lời khác tool | Validate; hiển thị giá trị cấu trúc trực tiếp từ nguồn đáng tin |

Retry chỉ phù hợp với lỗi tạm thời; lỗi xác thực, schema hoặc policy cần xử lý rõ ràng. Với side effect, phải thiết kế idempotency trước khi retry. `temperature=0` không bảo đảm tính đúng hay tính tái lập tuyệt đối.

### 6.3. Checklist đánh giá

1. **Dataset:** tập case bình thường, thiếu thông tin, tên trùng/không tồn tại, dữ liệu mâu thuẫn, input độc hại và tool lỗi/timeout.
2. **Chain:** đo chất lượng từng bước lẫn kết quả cuối; kiểm tra key, schema, dữ liệu trung gian, chi phí và thời gian.
3. **Tool selection:** tỷ lệ chọn đúng tool, gọi thừa/thiếu, đúng arguments, và có từ chối/đặt câu hỏi khi thiếu dữ kiện cần thiết.
4. **Final answer:** tính đúng, bám tool result, đầy đủ, không bịa nguồn; so sánh trực tiếp số liệu quan trọng với output có cấu trúc.
5. **Vận hành:** latency p50/p95, token/chi phí mỗi tác vụ, số vòng lặp, tỷ lệ lỗi/timeout, tỷ lệ phê duyệt và hiệu quả recovery.
6. **An toàn:** kiểm thử tenant isolation, least privilege, prompt injection, hành động ngoài scope và PII trong trace/log.
7. **Quan sát:** trace theo request và từng bước/tool call; giới hạn dữ liệu nhạy cảm, áp dụng retention và access control. Tracing cho phép chẩn đoán, không thay thế đánh giá độc lập.

## 7. Câu hỏi phỏng vấn và trả lời ngắn

1. **Sequential chain là gì?** Các bước xử lý được ghép tuần tự; đầu ra bước trước được ánh xạ thành đầu vào bước sau. Ví dụ gợi ý hoạt động rồi tạo lịch trình.
2. **LCEL `|` làm gì?** Kết hợp runnable thành pipeline; `.invoke()` chạy pipeline với input. Mỗi bước phải chấp nhận output của bước trước.
3. **Vì sao cần `{"activities": first_chain}`?** Để biến output của `first_chain` thành dictionary có key `activities`, khớp placeholder của prompt tiếp theo.
4. **`StrOutputParser()` có bảo đảm nội dung đúng không?** Không; nó chuyển output về text, không fact-check hay validate schema nghiệp vụ.
5. **Gọi `learning_prompt.invoke(...)` có gọi model không?** Không. Nó render prompt. Muốn sinh kế hoạch phải ghép prompt với model và thực thi.
6. **Làm sao giữ input gốc đến bước hai?** Đưa nó vào output mapping/state bằng passthrough hoặc assign; nếu mapping chỉ trả một key thì các key khác không tự được giữ.
7. **Chain có tự dừng chờ user chọn hoạt động không?** Không. Ví dụ slide chạy liền; phải điều phối hai lượt hoặc dùng workflow có state/interrupt.
8. **Agent là gì?** Một hệ thống dùng model đề xuất hành động dựa trên ngữ cảnh và công cụ được cấp; runtime chịu trách nhiệm thực thi và điều phối.
9. **ReAct hoạt động ra sao?** Quyết định → gọi tool → nhận observation → quyết định tiếp hoặc trả lời. Không cần giả định có thể xem toàn bộ suy luận nội bộ.
10. **Ai chạy tool?** Runtime của agent thực thi function/API tương ứng sau khi model tạo yêu cầu; model không trực tiếp chạy code chỉ vì đã sinh ra lời gọi.
11. **Tool có những metadata nào?** Tên, mô tả, schema input; còn có tùy chọn như `return_direct`. Tên và docstring mặc định có thể được suy ra từ function.
12. **Vì sao docstring quan trọng?** Nó giúp model phân biệt khả năng và điều kiện dùng tool; nhưng không bảo đảm chọn đúng hay thực thi an toàn.
13. **`.args` và type hints giúp gì?** Cung cấp schema tên và kiểu tham số cho tool calling/validation; vẫn cần validate ràng buộc nghiệp vụ và quyền truy cập.
14. **`return_direct=True` có ý nghĩa gì?** Với runtime hỗ trợ, trả kết quả tool trực tiếp thay vì tiếp tục cho model diễn đạt; không tự giải quyết xác thực hay kiểm tra dữ liệu.
15. **Vì sao câu trả lời cuối có thể khác tool output?** Model nhận tool result rồi sinh câu mới. Định dạng có thể khác, và nội dung cũng có nguy cơ bị thay đổi.
16. **Vì sao agent đắt/chậm hơn chain đơn giản?** Có thể cần nhiều vòng model + tool; mạng, retry và số lần gọi làm tăng chi phí/latency.
17. **Tool thất bại phải làm gì?** Phân biệt timeout, lỗi xác thực, lỗi dữ liệu và not-found; xử lý/ghi nhận phù hợp, retry có giới hạn chỉ khi an toàn, không báo thành công giả.
18. **Làm sao tránh truy cập sai tenant?** Xác thực và áp quyền ở backend/tool theo identity đáng tin cậy, giới hạn dữ liệu trả về; không dựa vào prompt hoặc tenant ID do model tự chọn.
19. **Làm sao đánh giá agent?** Đo chất lượng output, độ đúng của tool/arguments, số lần gọi, lỗi, latency, chi phí, an toàn và test adversarial trên bộ case đại diện.
20. **Khác biệt API khóa học và dự án mới?** Slide dùng `langgraph.prebuilt.create_react_agent` trong môi trường cũ; tài liệu hiện mô tả `langchain.agents.create_agent`. Kiểm tra migration và pin dependency thay vì giả định tương thích.

## 8. Checklist trước buổi phỏng vấn

- [ ] Tự giải thích luồng `destination -> activities -> itinerary`, chỉ rõ kiểu dữ liệu và vị trí parser.
- [ ] Viết được chain hai bước với các key khớp prompt; giải thích cách giữ input gốc.
- [ ] Phân biệt pipeline tự động với luồng có người dùng can thiệp.
- [ ] Vẽ được vòng lặp ReAct và giải thích vai trò model, runtime, tool, observation.
- [ ] Viết được `@tool` có docstring/type hints và gọi thử bằng `.invoke()`.
- [ ] Giải thích `AIMessage.tool_calls`, `ToolMessage`, câu trả lời cuối và rủi ro model diễn đạt lại.
- [ ] Thiết kế quyền truy cập, validation, timeout, giới hạn bước và xử lý side effect.
- [ ] Nêu cách đo chất lượng từng bước lẫn toàn hệ thống, cùng các giới hạn của ví dụ khóa học.
