# Ôn phỏng vấn AI Engineer: LangChain & Chatbot Mechanics

Tài liệu tổng hợp 10 bài trong chương, dựa trên transcript, summary và ảnh bài tập. Các phần **Góc phỏng vấn** mở rộng từ nội dung khóa học để phục vụ thiết kế ứng dụng thực tế. Slide PDF có trong thư mục nhưng không trích xuất được văn bản bằng công cụ hiện có; các nguồn còn lại đã được đối chiếu.

## Bản đồ kiến thức

| Bài | Trọng tâm | Nguồn |
|---|---|---|
| 1. The LangChain ecosystem | LangChain, LangSmith, LangGraph, tích hợp model | [Transcript](1.The%20LangChain%20ecosystem/Transcript.txt) |
| 2. OpenAI models in LangChain! | `ChatOpenAI`, `.invoke()`, `.content` | [Bài tập](2.OpenAI%20models%20in%20LangChain!/Screenshot%202026-12-14%20at%2020.26.06.png) |
| 3. Hugging Face models in LangChain! | `HuggingFacePipeline`, model local | [Bài tập](3.Hugging%20Face%20models%20in%20LangChain!/Screenshot%202026-12-14%20at%2020.26.25.png) |
| 4. Prompt templates | Biến đầu vào, `PromptTemplate`, chat roles | [Transcript](4.Prompt%20templates/Transcript.txt) |
| 5. Prompt templates and chaining | Ghép prompt và model bằng LCEL | [Bài tập](5.Prompt%20templates%20and%20chaining/Screenshot%202026-12-14%20at%2020.28.05.png) |
| 6. Chat prompt templates | `system`, `human`, `ai` | [Bài tập](6.Chat%20prompt%20templates/Screenshot%202026-12-14%20at%2020.28.22.png) |
| 7. Few-shot prompting | Học theo ví dụ trong prompt | [Transcript](7.Few-shot%20prompting/Transcript.txt) |
| 8. Creating the few-shot example set | Danh sách dictionary câu hỏi/trả lời | [Bài tập](8.Creating%20the%20few-shot%20example%20set/Screenshot%202026-12-14%20at%2020.29.32.png) |
| 9. Building the few-shot prompt template | Format ví dụ, suffix và input | [Bài tập](9.Building%20the%20few-shot%20prompt%20template/Screenshot%202026-12-14%20at%2020.29.51.png) |
| 10. Implementing few-shot prompting | Ghép few-shot template với model | [Bài tập](10.Implementing%20few-shot%20prompting/Screenshot%202026-12-14%20at%2020.30.09.png) |

## 1. Bức tranh tổng thể

**LangChain** cung cấp các thành phần và giao diện để xây dựng ứng dụng dùng LLM: model, prompt, chain và tích hợp với các dịch vụ khác. Nó tổ chức việc gọi các thành phần, không tự biến model thành chính xác hay đáng tin cậy.

- **LangChain**: tích hợp model và xây dựng workflow ứng dụng.
- **LangGraph**: xây dựng workflow/agent có trạng thái, nhiều bước và điều khiển luồng phức tạp.
- **LangSmith**: tracing, quan sát và đánh giá ứng dụng; hệ sinh thái cũng hỗ trợ triển khai. Không nên đồng nhất nó với chính model.
- **Partner integrations**: adapter kết nối provider model, cơ sở dữ liệu và các dịch vụ khác.

Ví dụ chatbot hỗ trợ khách hàng cần: nhận câu hỏi, phân biệt nhu cầu thông tin sản phẩm với sự cố đơn hàng, tìm bài hỗ trợ phù hợp và đưa nội dung đó vào prompt để model trả lời. Đây là kiến trúc định hướng của bài học, không phải một hệ thống hoàn chỉnh đã được triển khai ở chương này.

```text
Câu hỏi -> chọn luồng / tìm tài liệu phù hợp -> prompt -> model -> câu trả lời
```

**Góc phỏng vấn:** thư viện giúp chuẩn hóa tích hợp nhưng không loại bỏ khác biệt về chất lượng model, chi phí, giới hạn tốc độ, định dạng output hay khả năng hỗ trợ tính năng. Xác thực đầu ra và đo chất lượng vẫn là trách nhiệm của ứng dụng.

## 2. Gọi OpenAI chat model

`ChatOpenAI` thuộc gói tích hợp `langchain-openai`. Gọi `.invoke()` gửi yêu cầu đến API và thường trả về `AIMessage`; nội dung có thể xem qua `.content`.

```bash
pip install langchain-core langchain-openai
export OPENAI_API_KEY="your-key"
```

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
response = model.invoke("Nêu ba lý do sử dụng LangChain.")
print(response.content)
```

- Ví dụ của khóa học dùng `gpt-4o-mini` và placeholder key của môi trường học; chạy ngoài môi trường đó cần key hợp lệ, quyền truy cập model, kết nối mạng và có thể phát sinh chi phí.
- Không hard-code key vào mã nguồn hoặc commit key. Tên model, tham số và quyền truy cập có thể thay đổi theo provider và phiên bản thư viện.
- `temperature` tác động đến mức độ ngẫu nhiên khi sinh; `0` không đảm bảo câu trả lời đúng hoặc hoàn toàn tái lập. `max_completion_tokens` giới hạn token sinh khi model và integration hỗ trợ; tên tham số có thể khác theo model/API.
- Xử lý timeout, lỗi xác thực, quota và rate limit; retry có backoff cho lỗi tạm thời, không retry mù quáng với lỗi cấu hình. Tránh ghi log dữ liệu nhạy cảm.

## 3. Hugging Face và model chạy local

Khóa học dùng `HuggingFacePipeline` qua `langchain-huggingface`, tạo pipeline text generation từ model ID. Model weights thường phải được tải về trước khi inference local; tùy model có thể cần quyền truy cập, mạng, RAM/GPU phù hợp và chấp nhận license.

```bash
pip install langchain-huggingface transformers torch
```

```python
from langchain_huggingface import HuggingFacePipeline

model = HuggingFacePipeline.from_model_id(
    model_id="crumb/nano-mistral",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 20},
)
response = model.invoke("Hugging Face is")
print(response)
```

`max_new_tokens` là giới hạn số token sinh thêm, không phải tổng độ dài prompt. Model của bài tập rất nhỏ, phù hợp minh họa API hơn là đại diện chất lượng production. Đây là text-generation LLM wrapper: output thường là chuỗi, không mặc định có `.content` như `ChatOpenAI`; hành vi chính xác phụ thuộc integration/pipeline.

| Tiêu chí | API model như OpenAI | Model tự chạy như HF pipeline |
|---|---|---|
| Vận hành | Provider phục vụ inference | Tự quản lý tài nguyên, weights và serving |
| Chi phí | Theo chính sách provider và mức sử dụng | Hạ tầng, vận hành, điện toán và nhân sự |
| Dữ liệu | Gửi tới provider theo cấu hình/chính sách | Có thể giữ trong hạ tầng kiểm soát được nếu triển khai phù hợp |
| Chất lượng/độ trễ | Tùy model, mạng và tải | Tùy model, phần cứng, batching và tải |
| Quyền sử dụng | Điều khoản dịch vụ/API | Phải kiểm tra license và điều kiện từng model |

**Góc phỏng vấn:** giao diện `.invoke()` tương tự giúp thay provider, nhưng không đảm bảo thay model là có cùng prompt format, output type, context window, tool calling hay kết quả. Model tải từ Hugging Face không mặc nhiên là open source theo mọi định nghĩa; cần kiểm tra license.

## 4. PromptTemplate: cấu trúc prompt tái sử dụng

Prompt template là công thức gồm chỉ dẫn, context, ví dụ và các placeholder như `{concept}`. Nó tách prompt khỏi giá trị runtime, giúp tái sử dụng và thử nghiệm dễ hơn. `PromptTemplate` biểu diễn prompt dạng text; tự nó không gọi model.

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "Giải thích {concept} cho một {audience} trong ba câu."
)
rendered = prompt.invoke({"concept": "LCEL", "audience": "kỹ sư mới"})
print(rendered.to_string())
```

Các key đầu vào phải khớp tên placeholder; thiếu key sẽ gây lỗi khi render. Với cú pháp template mặc định, dùng `{{` và `}}` cho dấu ngoặc nhọn literal, ví dụ JSON mẫu. Kiểm tra prompt đã render trước khi gọi model để phát hiện thiếu context hoặc nhầm biến.

**Lưu ý bảo mật:** không coi dữ liệu do người dùng hoặc tài liệu bên ngoài cung cấp là instruction đáng tin cậy. Phân tách instruction và dữ liệu, hạn chế quyền tool, xác thực output và kiểm thử prompt injection; role hoặc dấu phân cách riêng lẻ không bảo đảm an toàn.

## 5. LCEL và chain

LangChain Expression Language (LCEL) dùng toán tử `|` để kết hợp các runnable. Trong `prompt | model`, output của prompt là input của model; chain chỉ chạy khi được gọi, chẳng hạn bằng `.invoke()`.

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

prompt = PromptTemplate.from_template("Trả lời ngắn gọn: {question}")
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
chain = prompt | model | StrOutputParser()

answer = chain.invoke({"question": "LangChain hỗ trợ xây dựng ứng dụng như thế nào?"})
print(answer)
```

Luồng kiểu dữ liệu: `dict` -> prompt value -> `AIMessage` -> `str`. Nếu bỏ `StrOutputParser`, output của chat model là message và có thể truy cập `.content`; với text model, output có thể là chuỗi. Parser chuyển đổi định dạng, không chứng minh nội dung đúng. Các runnable còn hỗ trợ những cách gọi như batch, async và streaming tùy thành phần/provider.

**Góc phỏng vấn:** chain là workflow được lập trình sẵn; agent thường dùng model để quyết định bước hoặc tool tiếp theo. Không cần agent cho một chuỗi cố định đơn giản.

## 6. ChatPromptTemplate và message roles

`ChatPromptTemplate` tạo danh sách message có vai trò thay vì chỉ một chuỗi text. Bài tập dùng:

- `system`: quy định hành vi và nhiệm vụ chung.
- `human`: đầu vào của người dùng.
- `ai`: câu trả lời trước đó hoặc câu trả lời mẫu; không phải lời gọi model mới.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "Bạn là chuyên gia địa lý. Chỉ liệt kê màu của quốc kỳ."),
    ("human", "Pháp"),
    ("ai", "Xanh dương, trắng, đỏ"),
    ("human", "{country}"),
])
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
response = (prompt | model).invoke({"country": "Nhật Bản"})
print(response.content)
```

Đây là one-shot: cặp `human`/`ai` minh họa format trước câu hỏi mới. Nội dung và mức ưu tiên role phụ thuộc provider/model. `ChatPromptTemplate` không tự lưu cuộc hội thoại: muốn nhiều lượt phải quản lý lịch sử và đưa message phù hợp vào mỗi lần gọi, đồng thời giới hạn context và bảo vệ dữ liệu người dùng.

| So sánh | `PromptTemplate` | `ChatPromptTemplate` |
|---|---|---|
| Cấu trúc | Một template text | Danh sách message có role |
| Phù hợp | Prompt văn bản, text-generation | Chat model, hội thoại, ví dụ theo lượt |
| Output khi render | Prompt value dạng text | Prompt value chứa các message |

## 7. Few-shot prompting

**Zero-shot** chỉ cung cấp chỉ dẫn; **one-shot** cung cấp một ví dụ; **few-shot** cung cấp một vài ví dụ input/output trong prompt. Model sử dụng các ví dụ như context tại thời điểm inference, thường để suy ra format hoặc quy tắc mong muốn. Việc này **không cập nhật weights**, không phải fine-tuning, và không đảm bảo model tổng quát hóa đúng.

Ví dụ hữu ích khi cần phân loại nhãn nội bộ, chuyển đổi format hoặc minh họa cách trả lời. Chọn ví dụ đúng, đa dạng, đại diện cho trường hợp biên; tránh mâu thuẫn và rò rỉ dữ liệu. Kiểm tra trên tập đánh giá riêng, không dùng chính ví dụ trong prompt làm bằng chứng tổng quát hóa.

Trade-off: thêm ví dụ có thể cải thiện một số nhiệm vụ nhưng tăng token, latency, chi phí và chiếm context window; ví dụ không liên quan, sai hoặc thứ tự khác cũng có thể làm kết quả xấu đi. Thử nghiệm số lượng, cách chọn và thứ tự thay vì giả định càng nhiều càng tốt.

## 8. Tạo bộ ví dụ

Bài tập mô tả một danh sách dictionary với hai key `question` và `answer`, gồm dữ kiện: Jack hoàn thành 36 khóa, đạt 284,320 XP và học nhiều nhất về Python. Các giá trị là dữ liệu minh họa của bài tập, không phải dữ kiện cần ghi nhớ cho phỏng vấn.

```python
examples = [
    {"question": "Jack đã hoàn thành bao nhiêu khóa học?", "answer": "36"},
    {"question": "Jack có bao nhiêu XP?", "answer": "284,320 XP"},
    {"question": "Jack học nhiều nhất về công nghệ nào?", "answer": "Python"},
]
```

Nếu dữ liệu nằm trong pandas DataFrame, `dataframe.to_dict(orient="records")` tạo list of dicts. Làm sạch dữ liệu và kiểm tra từng record có đủ các key mà template sử dụng; không đưa thông tin cá nhân nhạy cảm vào prompt khi chưa có cơ sở phù hợp.

## 9. Xây dựng FewShotPromptTemplate

Ví dụ độc lập bên dưới dùng cùng loại dữ liệu của bài tập. `example_prompt` định dạng từng record; `prefix` là chỉ dẫn chung; `suffix` chứa câu hỏi mới; `input_variables` mô tả biến cần truyền lúc chạy.

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {"question": "Jack đã hoàn thành bao nhiêu khóa học?", "answer": "36"},
    {"question": "Jack có bao nhiêu XP?", "answer": "284,320 XP"},
    {"question": "Jack học nhiều nhất về công nghệ nào?", "answer": "Python"},
]
example_prompt = PromptTemplate.from_template(
    "Question: {question}\nAnswer: {answer}"
)
few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Trả lời ngắn gọn dựa trên các ví dụ sau.",
    suffix="Question: {input}\nAnswer:",
    input_variables=["input"],
)
rendered = few_shot_prompt.invoke({"input": "Jack học công nghệ gì nhiều nhất?"})
print(rendered.to_string())
```

Prompt sau render có dạng:

```text
Trả lời ngắn gọn dựa trên các ví dụ sau.

Question: Jack đã hoàn thành bao nhiêu khóa học?
Answer: 36

Question: Jack có bao nhiêu XP?
Answer: 284,320 XP

Question: Jack học nhiều nhất về công nghệ nào?
Answer: Python

Question: Jack học công nghệ gì nhiều nhất?
Answer:
```

Trong bài gốc, `suffix` chỉ gồm `Question: {input}`; ví dụ ở đây bổ sung `Answer:` để làm rõ format mong muốn. Key `question` và `answer` thuộc từng ví dụ; `input` là key của câu hỏi mới. Lỗi thường gặp là nhầm hai nhóm key hoặc thiếu biến trong suffix. `FewShotPromptTemplate` giúp quản lý nhiều ví dụ thuận tiện; `PromptTemplate` hay `ChatPromptTemplate` vẫn có thể chứa ví dụ thủ công.

## 10. Kết hợp few-shot với model

Tiếp tục từ `few_shot_prompt` ở mục 9:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
chain = few_shot_prompt | model | StrOutputParser()
answer = chain.invoke({"input": "Jack học công nghệ gì nhiều nhất?"})
print(answer)
```

Đầu ra kỳ vọng về mặt ngữ nghĩa là `Python`, nhưng model có thể trả lời khác; cần đánh giá thực tế. Ví dụ trong prompt vừa minh họa format vừa cung cấp dữ kiện tĩnh. Với tri thức thay đổi liên tục hoặc kho tài liệu lớn, cân nhắc retrieval/RAG thay vì nhồi mọi dữ kiện vào few-shot. RAG cung cấp context được truy xuất, còn few-shot minh họa hành vi; có thể kết hợp hai kỹ thuật.

## 11. Những câu hỏi phỏng vấn trọng tâm

1. **LangChain giải quyết gì?** Cung cấp các abstraction và integration để kết nối prompt, model và những bước khác; đổi lại cần quản lý dependency, phiên bản và hiểu lỗi nằm ở lớp nào.
2. **LangChain, LangGraph và LangSmith khác nhau thế nào?** Lần lượt là công cụ xây dựng ứng dụng/integration, điều phối workflow/agent có trạng thái, và quan sát/đánh giá vòng đời ứng dụng.
3. **Vì sao không gọi model API trực tiếp?** API trực tiếp có thể đơn giản hơn cho ứng dụng nhỏ; LangChain hữu ích khi cần composition, tích hợp hoặc workflow chung. Không nên thêm framework chỉ vì có thể dùng.
4. **Prompt template có gọi LLM không?** Không; nó render prompt từ biến. Chỉ khi gọi model hoặc chain chứa model mới phát sinh inference.
5. **`prompt | model` hoạt động ra sao?** Tạo sequence runnable: input được render thành prompt rồi đưa vào model. `.invoke()` thực thi sequence; output type phụ thuộc bước cuối.
6. **Khi nào dùng chat template?** Khi cần role, lịch sử hội thoại hoặc ví dụ theo lượt; dùng text template cho prompt văn bản đơn giản khi phù hợp model.
7. **Có thể đổi OpenAI sang model Hugging Face chỉ bằng thay class không?** Không nên giả định vậy: còn output type, tokenizer/chat template, context, tham số sinh, khả năng và chất lượng cần kiểm tra.
8. **Few-shot có train model không?** Không. Ví dụ chỉ nằm trong context lúc inference; fine-tuning cập nhật tham số model thông qua huấn luyện.
9. **Chọn ví dụ few-shot như thế nào?** Đại diện, chính xác, nhất quán, phủ edge case, vừa token budget; đánh giá trên tập chưa thấy và so sánh với zero-shot.
10. **Few-shot khác RAG như thế nào?** Few-shot chủ yếu chỉ ra cách xử lý qua ví dụ; RAG truy xuất nội dung liên quan để grounding. Ví dụ cũng có thể chứa facts, nhưng không thay thế kho tri thức cập nhật.
11. **Temperature 0 có làm output chắc chắn đúng và giống hệt?** Không. Nó chỉ giảm tính ngẫu nhiên theo cách provider/model hỗ trợ; backend và model vẫn có thể tạo khác biệt hoặc sai.
12. **Làm sao đánh giá chatbot?** Tạo tập test đại diện; đo độ đúng theo tác vụ, khả năng bám nguồn và từ chối khi thiếu dữ kiện, cùng latency, chi phí, lỗi và độ an toàn. Dùng đánh giá tự động kết hợp con người, theo dõi hồi quy sau thay đổi.
13. **System prompt có ngăn prompt injection hoàn toàn không?** Không. Cần phân định dữ liệu không tin cậy, giới hạn tool/quyền, xác thực đầu ra và kiểm thử tấn công nhiều lớp.
14. **Chain có tự nhớ hội thoại không?** Không mặc định. Ứng dụng phải lưu, chọn và cung cấp lịch sử phù hợp, có chính sách token và bảo mật.

## 12. Checklist thực hành và production

- [ ] Render prompt và kiểm tra tên biến, thứ tự message, ví dụ và dữ liệu không tin cậy.
- [ ] Xác định input/output type từng bước, nhất là `AIMessage` so với `str`.
- [ ] Đánh giá baseline zero-shot so với few-shot trên tập test riêng, bao gồm edge case.
- [ ] Đo chất lượng, token, latency và chi phí; theo dõi lỗi theo provider/model.
- [ ] Giới hạn context, input/output token và thời gian chờ; xử lý rate limit, timeout và quota.
- [ ] Quản lý secrets bằng môi trường/secret manager; không log key hoặc dữ liệu nhạy cảm.
- [ ] Thử prompt injection, output sai format, thiếu thông tin và yêu cầu ngoài phạm vi.
- [ ] Theo dõi phiên bản thư viện, model, prompt và dữ liệu; chạy regression test trước khi đổi.

## Tài liệu tham khảo

- [LangChain integrations](https://python.langchain.com/docs/integrations/providers/)
- [LangChain Python documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [OpenAI API quickstart](https://platform.openai.com/docs/quickstart)
- [Hugging Face model hub](https://huggingface.co/models)

Các ví dụ phụ thuộc phiên bản package, model còn khả dụng, môi trường và thông tin xác thực. Kiểm tra tài liệu chính thức tương ứng trước khi chạy production.