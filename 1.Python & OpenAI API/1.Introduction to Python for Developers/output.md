# Python nền tảng cho AI Engineer — Tổng hợp kiến thức và ôn phỏng vấn

## 1. Phạm vi và bản đồ kiến thức

Tài liệu tổng hợp toàn bộ **3 chương, 11 bài** trong *Introduction to Python for Developers*, dựa trên transcript, summary và slide PDF. Mỗi chương có nhiều bản PDF trùng nội dung. Các mục **Mở rộng** bổ sung kiến thức cần thiết khi phỏng vấn hoặc làm AI Engineering, không hàm ý khóa học đã dạy toàn bộ các chủ đề đó.

| Chương | Bài | Kiến thức cốt lõi |
|---|---|---|
| Introduction to Python | What is Python? | Ngôn ngữ, script, `print()`, comment, thực hành phát triển |
| | Variables, strings, integers | Gán và đặt tên biến; chuỗi; số nguyên |
| | Common data types | `float`, `bool`, `type()`, toán tử |
| Working with Data Types | Working with strings | Chuỗi nhiều dòng; `replace()`, `lower()`, `upper()` |
| | Lists | Danh sách, index, negative index, slicing, step |
| | Dictionaries | Key-value, tra cứu, cập nhật, `keys()`, `values()`, `items()` |
| | Sets and tuples | Tập hợp duy nhất; tuple có thứ tự và bất biến |
| Control flow and loops | Conditional statements and operators | So sánh; `if` / `elif` / `else`; indentation |
| | For loops | Duyệt iterable, dictionary, `range()` |
| | While loops | Lặp theo điều kiện, tiến trình, vòng lặp vô hạn, `break` |
| | Building a workflow | `in`, `not`, `and`, `or`, `+=`, `-=`, `append()` |

### Tóm tắt 60 giây

Python là ngôn ngữ đa dụng, dễ đọc và có hệ sinh thái phong phú. Biến là **tên tham chiếu tới object**; kiểu thuộc về object và được xác định khi chạy. Các kiểu nền tảng gồm `str`, `int`, `float`, `bool`, cùng `list`, `dict`, `set`, `tuple`. `list` có thứ tự và sửa được; `dict` ánh xạ key tới value; `set` chứa phần tử duy nhất; `tuple` có thứ tự và không thể thay phần tử trực tiếp. `if` chọn nhánh, `for` duyệt iterable, `while` lặp khi điều kiện còn đúng. Kết hợp các cấu trúc này để làm sạch dữ liệu, kiểm tra đầu vào và xử lý kết quả model/API.

**Giới hạn:** Khóa này là nền tảng Python; không dạy đầy đủ API OpenAI, machine learning, NumPy, pandas, concurrency hay triển khai production. Không nên coi việc nắm tài liệu này là đủ cho toàn bộ vòng phỏng vấn AI Engineer.

---

## 2. Python, script và cách làm việc

- Python là ngôn ngữ **general-purpose**, mã nguồn mở, có cú pháp dễ đọc và cộng đồng lớn; dùng cho ứng dụng, tự động hóa, web, phân tích dữ liệu và AI.
- Một **script** thường là file `.py` chứa mã Python. Chạy ví dụ bằng `python3 script.py` nếu môi trường có Python 3.
- `print()` hiển thị giá trị để quan sát chương trình. Trong sản phẩm thực tế, logging có cấu hình thường phù hợp hơn cho chẩn đoán; không log secret hoặc dữ liệu cá nhân không cần thiết.
- `#` bắt đầu comment; dùng để giải thích điều không hiển nhiên, không thay thế tên biến rõ ràng.
- Quy trình khóa học: bắt đầu nhỏ → chạy và kiểm tra → cải tiến → ghi chép, làm rõ giả định. Ví dụ xuyên suốt là **recipe scaler**: thay đổi định lượng món ăn và tạo danh sách cần mua.

```python
ingredient_name = "tomato"
print("Ingredient:", ingredient_name)
```

### Mở rộng: góc nhìn AI Engineer

Python phổ biến trong AI nhờ thư viện và khả năng tích hợp hệ thống. Tuy nhiên, tốc độ thực thi tùy tác vụ và implementation: nhiều phép toán của thư viện số chạy trong native code/GPU, không phải mọi vòng lặp Python đều nhanh. Chọn công cụ dựa trên profiling và đặc điểm workload thay vì khẳng định Python luôn nhanh hoặc luôn chậm.

---

## 3. Biến, kiểu dữ liệu và phép toán

### 3.1. Gán và đặt tên

```python
ingredient_name = "tomatoes"
ingredient_quantity = 2
ingredient_quantity = 1
print(ingredient_name, ingredient_quantity)  # tomatoes 1
```

- `=` gán/rebind tên tới object; `==` so sánh giá trị.
- Tên nên mô tả ý nghĩa, dùng `snake_case`: `ingredient_quantity`, `is_in_stock`.
- Python **dynamic typing**: không cần khai báo kiểu biến trước; `type(value)` trả về object kiểu, ví dụ `<class 'int'>`.
- Khi gán `b = a`, hai tên có thể cùng tham chiếu một object; nếu object mutable bị sửa thông qua một tên thì tên còn lại cũng thấy thay đổi. Xem mục 5.6.

### 3.2. Kiểu phổ biến

| Kiểu | Ví dụ | Ý nghĩa / lưu ý |
|---|---|---|
| `str` | `"pasta"`, `'20-minute recipe'` | Văn bản; chữ số trong dấu nháy vẫn là text |
| `int` | `2`, `-5`, `0` | Số nguyên |
| `float` | `1.5`, `-0.25` | Số dấu phẩy động; không phải mọi số thập phân đều biểu diễn chính xác |
| `bool` | `True`, `False` | Giá trị logic; viết hoa và không đặt trong dấu nháy |
| `NoneType` | `None` | **Mở rộng:** thường biểu thị không có giá trị; khác `0`, `False` và chuỗi rỗng |

```python
name = "tomato"
quantity = 2
weight = 1.5
in_stock = True
print(type(name), type(quantity), type(weight), type(in_stock))
```

### 3.3. Toán tử số và chuỗi

| Toán tử | Số | Ví dụ |
|---|---|---|
| `+`, `-`, `*` | Cộng, trừ, nhân | `2 + 1.5 == 3.5` |
| `/` | Chia thực | `5 / 2 == 2.5`, `4 / 2 == 2.0` |
| `//`, `%`, `**` | **Mở rộng:** chia lấy phần sàn, chia dư, lũy thừa | `5 // 2 == 2`, `5 % 2 == 1`, `2 ** 3 == 8` |

Với chuỗi, `+` nối hai chuỗi và `*` lặp chuỗi theo số nguyên:

```python
print("AI" + " Engineer")  # AI Engineer
print("ha" * 3)            # hahaha
```

`"2" + "3"` cho `"23"`, không phải `5`; `"2" + 3` gây `TypeError`. Chuyển kiểu tường minh khi hợp lệ, ví dụ `int("2") + 3`; `int("hai")` gây `ValueError`. Chia cho 0 gây `ZeroDivisionError`.

**Mở rộng — số thực:** `0.1 + 0.2 == 0.3` có thể là `False` vì biểu diễn dấu phẩy động. Dùng `math.isclose()` với tolerance phù hợp khi so sánh gần đúng; với tiền hoặc yêu cầu thập phân chính xác, cân nhắc `decimal.Decimal` và chính sách làm tròn.

---

## 4. Strings: văn bản và xử lý đầu vào

### 4.1. Tạo và sử dụng chuỗi

```python
name = "Chef's seasoning"  # Cũng có thể escape: 'Chef\'s seasoning'
instructions = """Step 1: Prepare ingredients.
Step 2: Cook the pasta."""
print(name)
print(instructions)
```

Nháy đơn và nháy kép hoạt động tương đương; triple quotes tạo chuỗi nhiều dòng, giữ cả ký tự xuống dòng trong nội dung. Một chuỗi triple-quoted ở vị trí thích hợp cũng có thể là **docstring**, không phải comment thông thường.

Chuỗi là sequence có thứ tự, hỗ trợ index và slice, nhưng **immutable**: không thể thay `name[0]` trực tiếp.

### 4.2. Các method quan trọng

```python
message = "Hello, George!"
updated = message.replace("George", "John")
ingredient = "Basil Leaves"
print(updated)              # Hello, John!
print(ingredient.lower())   # basil leaves
print(ingredient.upper())   # BASIL LEAVES
print(message)              # Hello, George! (không bị sửa)
```

Method được gọi qua `object.method(...)`; với string, các method trên trả về **chuỗi mới**. Muốn giữ kết quả, gán lại tên hoặc lưu vào biến khác.

**Mở rộng cho xử lý văn bản AI:**

- `text.strip()` bỏ whitespace ở hai đầu; `split()` và `" ".join(parts)` tách/nối theo quy tắc chỉ định.
- `lower()` hoặc `casefold()` có thể hữu ích cho so sánh không phân biệt hoa thường, nhưng không nên mặc định chuẩn hóa mọi prompt, ID, email hoặc dữ liệu người dùng: có thể làm mất thông tin hay thay đổi ý nghĩa. Xác định quy tắc theo domain.
- `f"{name}: {quantity}"` thuận tiện để định dạng; nội dung người dùng vẫn cần được xử lý theo ngữ cảnh, không nên tự động xem là chỉ dẫn đáng tin.
- So sánh chuỗi bằng `<`, `>` theo thứ tự từ điển dựa trên code point Unicode, **không nhất thiết** theo thứ tự chữ cái/ngôn ngữ tự nhiên.

---

## 5. Cấu trúc dữ liệu

### 5.1. So sánh nhanh

| Cấu trúc | Cú pháp | Thứ tự / truy cập | Trùng lặp | Sửa cấu trúc |
|---|---|---|---|---|
| `list` | `["a", "b"]` | Có thứ tự, theo index | Cho phép | Có |
| `dict` | `{"a": 1}` | Giữ thứ tự chèn trong Python 3.7+; tra theo key | Key duy nhất; value có thể trùng | Có |
| `set` | `{"a", "b"}` | Không đảm bảo thứ tự; không truy cập bằng index | Phần tử duy nhất | Thêm/xóa được |
| `tuple` | `("a", "b")` | Có thứ tự, theo index | Cho phép | Không thay phần tử trực tiếp |

Chọn theo ý nghĩa: danh sách message có thứ tự → `list`; thuộc tính record → `dict`; ID đã xử lý → `set`; một cặp tọa độ hoặc record cố định → `tuple`. Các collection có thể lồng nhau.

### 5.2. List: index, slice và append

```python
ingredients = ["pasta", "tomatoes", "garlic", "basil", "olive oil", "salt"]

print(ingredients[0])     # pasta: index đầu là 0
print(ingredients[-1])    # salt: phần tử cuối
print(ingredients[1:3])   # ['tomatoes', 'garlic']
print(ingredients[3:])    # ['basil', 'olive oil', 'salt']
print(ingredients[:3])    # ['pasta', 'tomatoes', 'garlic']
print(ingredients[::2])   # ['pasta', 'garlic', 'olive oil']
print(ingredients[1::3])  # ['tomatoes', 'olive oil']

ingredients.append("pepper")
ingredients[0] = "rice"
```

`sequence[start:stop:step]` bao gồm `start`, không bao gồm `stop`; có thể bỏ từng thành phần. Index vượt phạm vi gây `IndexError`, kể cả `[-1]` trên list rỗng; slice ngoài phạm vi thường trả phần hợp lệ hoặc list rỗng. Step không được bằng 0. Slicing list tạo **list mới nhưng sao chép nông** các tham chiếu phần tử.

### 5.3. Dict: key-value

```python
recipe = {"pasta": 500, "tomatoes": 400, "garlic": 15}
print(recipe["pasta"])       # 500
recipe["basil"] = 20         # Thêm key
recipe["pasta"] = 1000       # Cập nhật value

print(list(recipe.keys()))   # Danh sách các key
print(list(recipe.values())) # Danh sách các value
print(list(recipe.items()))  # Danh sách các tuple (key, value)
```

- Key phải **hashable** và duy nhất theo cơ chế equality/hash; value có thể là bất kỳ object nào. Key giống nhau trong dict literal khiến giá trị xuất hiện sau ghi đè giá trị trước.
- `keys()`, `values()`, `items()` trả về **view động**, không phải list; `list(...)` tạo bản chụp dưới dạng list.
- `recipe["salt"]` gây `KeyError` nếu thiếu. `recipe.get("salt")` trả `None` nếu thiếu; `recipe.get("salt", 0)` trả `0` nếu thiếu. Nếu key tồn tại với value `None`, `get()` vẫn trả `None`, không thay bằng default.
- `key in recipe` kiểm tra **key**, không kiểm tra value. Dùng `key in recipe` để phân biệt key thiếu với key có value `None`, `0` hoặc `False`.

### 5.4. Set: phần tử duy nhất

```python
names = ["pasta", "garlic", "pasta"]
unique_names = set(names)
unique_names.add("basil")
unique_names.discard("garlic")
print(sorted(unique_names))  # ['basil', 'pasta']
empty_set = set()            # {} tạo dict rỗng, không phải set
```

Set mutable: có thể thêm/xóa phần tử, nhưng bản thân phần tử phải hashable. Không truy cập `unique_names[0]`; không dựa vào thứ tự khi duyệt. `sorted(set_value)` trả **list** mới có thứ tự, miễn là các phần tử so sánh được. Chuyển list sang set loại trùng nhưng không bảo toàn thứ tự như một hợp đồng.

**Mở rộng:** `a | b`, `a & b`, `a - b` lần lượt là hợp, giao và hiệu; hữu ích khi so sánh ID tài liệu hoặc nhãn.

### 5.5. Tuple: thứ tự cố định

```python
serving_sizes = (1, 2, 4, 6, 8)
print(serving_sizes[1])  # 2
one_item = (1,)          # Dấu phẩy tạo tuple một phần tử
ingredient, quantity = ("pasta", 500)
```

Tuple không cho thêm, xóa hoặc gán lại phần tử. Tuy nhiên, **bất biến là nông**: nếu tuple chứa list, nội dung list vẫn có thể thay đổi. Tuple chỉ hashable nếu các phần tử của nó cũng hashable. Unpacking dùng trong `for key, value in recipe.items()`.

### 5.6. Mở rộng: mutable, aliasing và copy

```python
original = [{"text": "hello"}]
alias = original
shallow = original.copy()

alias.append({"text": "world"})
shallow[0]["text"] = "updated"
print(original)  # [{'text': 'updated'}, {'text': 'world'}]
```

`alias` cùng object list với `original`; `shallow` là list khác nhưng phần tử lồng bên trong vẫn được chia sẻ. Khi cần sao chép độc lập cả cấu trúc lồng, cân nhắc `copy.deepcopy()` và kiểm tra ngữ nghĩa/chi phí của object cụ thể. `==` so sánh giá trị; `is` kiểm tra có phải **cùng object**. Dùng `value is None` để kiểm tra `None`, không dùng `is` thay cho so sánh giá trị tổng quát.

### 5.7. Mở rộng: độ phức tạp thường gặp

Với `n` phần tử, trong các implementation Python phổ biến:

| Thao tác | Thời gian điển hình | Lưu ý |
|---|---|---|
| List/tuple index | O(1) | Truy cập theo vị trí |
| `x in list` | O(n) | Có thể phải duyệt nhiều phần tử |
| `x in set`, `key in dict` | Trung bình O(1) | Trường hợp xấu O(n), phụ thuộc hash và dữ liệu |
| Duyệt collection | O(n) | Không tính chi phí xử lý từng phần tử |
| `list.append(x)` | Trung bình khấu hao O(1) | Đôi lúc phải cấp phát lại |
| `sorted(values)` | O(n log n) trong trường hợp xấu | Cần bộ nhớ cho list kết quả |

Đây là mô hình phân tích, không phải cam kết độ trễ thực tế. Với dữ liệu nhỏ, chi phí chuyển sang set và bộ nhớ bổ sung có thể không đáng; đo với workload thật.

---

## 6. Điều kiện và logic

### 6.1. So sánh và phân nhánh

| Toán tử | Ý nghĩa |
|---|---|
| `==`, `!=` | Bằng, khác |
| `<`, `<=` | Nhỏ hơn, nhỏ hơn hoặc bằng |
| `>`, `>=` | Lớn hơn, lớn hơn hoặc bằng |

```python
pasta_quantity = 200
required_quantity = 500

if pasta_quantity >= required_quantity:
    print("Enough for the full recipe")
elif pasta_quantity >= 300:
    print("Consider a smaller portion")
else:
    print("Not enough pasta")
```

Python chạy **nhánh đầu tiên** có điều kiện đúng; `else` chạy nếu các điều kiện trước đều sai. Sau dấu `:` là block thụt lề; thông thường dùng 4 dấu cách nhất quán, không trộn tab và space. Thứ tự điều kiện quan trọng khi các khoảng giá trị chồng lấn.

### 6.2. Membership và Boolean

```python
recipe = {"pasta": 500, "olive oil": 30}
pantry_items = ["flour", "sugar", "olive oil"]

print("pasta" in recipe)          # True: kiểm tra key
print("salt" not in pantry_items) # True
print(600 >= 500 and 30 >= 30)    # True: cả hai
print(200 >= 500 or 30 >= 30)     # True: ít nhất một
print(not False)                  # True
```

`and` và `or` **short-circuit**: không đánh giá vế sau nếu kết quả đã xác định. Ví dụ `record is not None and record["status"] == "ok"` không truy cập `record` khi nó là `None`; tuy nhiên vẫn có thể `KeyError` nếu thiếu `"status"`.

**Mở rộng:** `and`/`or` trả về một operand, không nhất thiết là `bool`; `[] or ["fallback"]` trả list fallback. Các giá trị như `0`, `""`, `[]`, `{}`, `None` là falsy. Vì vậy `value or default` có thể thay cả giá trị hợp lệ `0`; kiểm tra `is None` hoặc membership tường minh khi cần.

---

## 7. Vòng lặp và workflow

### 7.1. `for`: duyệt từng phần tử

```python
ingredients = ["pasta", "tomatoes", "garlic"]
for ingredient in ingredients:
    print(ingredient)

recipe = {"pasta": 500, "tomatoes": 400, "garlic": 15}
for name, quantity in recipe.items():
    if quantity >= 100:
        print(name, ":", quantity * 2, "grams")

for i in range(1, 6):
    print(i)  # 1, 2, 3, 4, 5
```

- `range(start, stop, step)` không bao gồm `stop`; `range(5)` bắt đầu từ 0.
- Có thể duyệt `str` theo ký tự; duyệt `dict` trực tiếp lấy key, hoặc dùng `.values()` / `.items()`.
- `.items()` cung cấp cặp `(key, value)` được unpack thành hai biến.
- **Đính chính thuật ngữ:** `ingredients` là iterable; `ingredient` là **biến vòng lặp** chứa từng phần tử, không nhất thiết là index hoặc iterator. Iterator là object cung cấp lần lượt phần tử qua `__next__()`; Python tạo/lấy iterator để thực hiện `for`.

### 7.2. `while`: lặp khi điều kiện đúng

```python
ingredients_to_add = 5
items_added = 0

while items_added < ingredients_to_add:
    items_added += 1
    remaining = ingredients_to_add - items_added
    if remaining > 3:
        print("Several ingredients remaining")
    elif remaining > 0:
        print("Almost done")
    else:
        print("Shopping list complete")
```

`if` đánh giá nhánh một lần; `while` đánh giá lại điều kiện trước mỗi vòng. Luôn xác định điều kiện dừng và cách trạng thái tiến tới điều kiện đó. Quên cập nhật `items_added` có thể tạo vòng lặp vô hạn. `break` thoát vòng lặp gần nhất; `continue` chuyển sang lượt tiếp theo. Trong terminal thông thường, **Ctrl+C** gửi ngắt tới chương trình đang chạy, kể cả trên macOS; phím cụ thể có thể tùy môi trường.

`x += 1` tăng giá trị, `x -= 1` giảm giá trị. Với object mutable, augmented assignment có thể thay đổi object tại chỗ, nên không phải lúc nào cũng tương đương hoàn toàn với tạo object mới.

### 7.3. Chọn `for` hay `while`?

- Dùng `for` khi có collection/iterable hoặc số lần lặp đã biết.
- Dùng `while` khi điều kiện dừng phụ thuộc trạng thái thay đổi, chẳng hạn polling hoặc retry.
- Với retry thực tế, cần **giới hạn số lần**, timeout, chính sách backoff và xử lý lỗi phù hợp; vòng `while True` không có giới hạn có thể treo hoặc tạo tải không cần thiết.

### 7.4. Workflow hoàn chỉnh: recipe scaler và shopping list

Ví dụ dưới đây mở rộng bài học để tính **số lượng còn thiếu**, không chỉ tên nguyên liệu. Đơn vị của recipe và pantry phải khớp theo từng nguyên liệu; ví dụ dùng gram. Chính sách rõ ràng: key pantry thiếu nghĩa là chưa có nguyên liệu; pantry có giá trị âm hoặc `None` không phải dữ liệu hợp lệ.

```python
def shopping_requirements(recipe, pantry, factor):
    if factor <= 0:
        raise ValueError("factor must be positive")

    shopping_list = []
    for ingredient, quantity in recipe.items():
        if quantity < 0:
            raise ValueError(f"negative recipe quantity: {ingredient}")
        available = pantry.get(ingredient, 0)
        if available < 0:
            raise ValueError(f"negative pantry quantity: {ingredient}")
        needed = quantity * factor
        if needed > available:
            shopping_list.append((ingredient, needed - available))
    return shopping_list


recipe = {"pasta": 500, "tomatoes": 400, "garlic": 15}
pantry = {"pasta": 600, "garlic": 40}
shopping_list = shopping_requirements(recipe, pantry, factor=2)
for ingredient, shortage in shopping_list:
    print(f"{ingredient}: {shortage} g")
```

Kết quả:

```text
pasta: 400 g
tomatoes: 800 g
```

`garlic` không xuất hiện vì cần 30 g và đã có 40 g. Ví dụ giả định số lượng và factor là số hữu hạn hợp lệ; nếu nhận dữ liệu bên ngoài, cần validate kiểu, giá trị hữu hạn, đơn vị và chính sách làm tròn trước khi tính.

---

## 8. Mở rộng: áp dụng trực tiếp vào AI Engineering

### 8.1. Xử lý record và kiểm tra dữ liệu

Các nguyên lý khóa học thường xuất hiện trong pipeline: list cho batch, dict cho từng record, set để theo dõi ID đã gặp và điều kiện để từ chối dữ liệu sai.

```python
def validate_documents(documents):
    seen = set()
    validated = []
    for document in documents:
        doc_id = document.get("id")
        text = document.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document id must be a non-empty string")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document {doc_id!r} must have non-empty text")
        if doc_id in seen:
            raise ValueError(f"duplicate document id: {doc_id}")
        seen.add(doc_id)
        validated.append({"id": doc_id, "text": text})
    return validated
```

Ví dụ cố ý **báo lỗi** khi ID trùng thay vì âm thầm bỏ record: nếu nghiệp vụ cần deduplicate, phải quyết định giữ bản nào, xử lý xung đột và báo cáo số record bị loại. `strip()` ở đây chỉ để kiểm tra rỗng; ID và text trả về không bị thay đổi. Đây là ví dụ Python thuần, không phải trình xác thực schema đầy đủ.

### 8.2. Khi làm việc với model/API

- Payload JSON thường được biểu diễn bằng `dict` và `list` trong Python, nhưng JSON không có mọi kiểu Python: ví dụ `tuple`/`set` không phải kiểu JSON gốc. Kiểm tra schema và serialize bằng thư viện phù hợp.
- Không giả định key trong response luôn tồn tại hoặc giá trị luôn đúng kiểu; kiểm tra hợp đồng API, validate và báo lỗi có ngữ cảnh.
- Với danh sách message, thứ tự rất quan trọng. Dùng list, không dùng set để loại trùng một cách tùy tiện.
- Batch lớn: hiểu memory/copy, slicing và kích thước batch; không đồng nhất số ký tự, byte và token.
- Với dữ liệu người dùng, không in API key, prompt nhạy cảm hoặc response chứa thông tin cá nhân vào log. Xác định chính sách lưu trữ và redaction phù hợp.
- Khi xử lý API thực tế: timeout, retry có giới hạn, rate limit, lỗi có thể/không thể retry và khả năng thao tác bị lặp cần được thiết kế theo hợp đồng cụ thể của API.

---

## 9. Các lỗi và bẫy phỏng vấn thường gặp

| Tình huống | Kết quả / cách xử lý |
|---|---|
| Nhầm `=` và `==` | `=` gán; `==` so sánh |
| Ghi `true`, `"True"` thay vì `True` | `true` thường gây `NameError`; `"True"` là string |
| `items[-1]` khi list rỗng | `IndexError`; kiểm tra list trước |
| Nhầm stop trong slice/range là inclusive | Stop bị loại: `[1:3]` lấy index 1 và 2 |
| Gọi `text.lower()` nhưng không lưu kết quả | String không đổi; gán `text = text.lower()` nếu muốn dùng kết quả |
| `d["missing"]` | `KeyError`; dùng `get()` hoặc kiểm tra membership theo chính sách |
| `dict.items()` là list | Thực tế là view; dùng `list(d.items())` khi cần list |
| Dùng `{}` tạo set rỗng | `{}` là dict; dùng `set()` |
| Giả định set có thứ tự ổn định | Set không đảm bảo thứ tự; sort nếu cần kết quả có thứ tự |
| Nghĩ tuple chứa list thì mọi thứ đều không đổi | Tuple không thay được phần tử, nhưng list bên trong vẫn mutable |
| `for item in items`: gọi `item` là iterator/index | `item` là giá trị mỗi lượt; dùng `enumerate(items)` nếu cần index |
| Dùng `is` để so sánh chuỗi/số theo giá trị | Dùng `==`; `is` kiểm tra identity |
| `value or default` với value bằng `0` | `0` là falsy; kiểm tra `is None` nếu 0 hợp lệ |
| Quên cập nhật điều kiện `while` | Có thể lặp vô hạn; đảm bảo tiến trình và giới hạn phù hợp |
| Duyệt dict rồi thêm/xóa key của chính dict | Có thể gây `RuntimeError`; thiết kế lại hoặc duyệt bản snapshot phù hợp |

---

## 10. Câu hỏi phỏng vấn và trả lời ngắn

1. **Vì sao Python phổ biến trong AI?** Cú pháp dễ đọc, hệ sinh thái thư viện lớn và tích hợp tốt với native code/GPU; vẫn phải đo hiệu năng từng workload.
2. **Dynamic typing là gì?** Kiểu gắn với object tại runtime, tên có thể tham chiếu object kiểu khác sau khi gán lại; không có nghĩa là mọi phép toán giữa các kiểu đều hợp lệ.
3. **`list` khác `tuple` thế nào?** Cả hai có thứ tự và index; list mutable, tuple không thay phần tử trực tiếp. Mutable object bên trong tuple vẫn có thể đổi.
4. **`dict` khác `set` thế nào?** Dict ánh xạ key-value; set lưu phần tử duy nhất. Cả key của dict và phần tử set cần hashable.
5. **`{}` và `set()` khác gì?** `{}` là dict rỗng; `set()` là set rỗng.
6. **Dict có thứ tự không?** Python 3.7+ đảm bảo thứ tự chèn khi duyệt; tra cứu vẫn theo key, không phải index.
7. **`items()` trả gì?** Một view động của các cặp key-value; mỗi cặp có thể unpack.
8. **Phân biệt `==` và `is`?** `==` kiểm tra equality theo định nghĩa kiểu; `is` kiểm tra identity. Dùng `is None` cho sentinel `None`.
9. **`[1:4]` lấy gì?** Lấy các phần tử tại index 1, 2, 3; index 4 bị loại.
10. **`append()` khác nối list ra sao?** `append(x)` thêm một object `x` vào list hiện tại; `a + b` tạo list mới chứa các phần tử của hai list. `append([1, 2])` thêm một list lồng.
11. **Tại sao dùng set để kiểm tra ID?** Membership thường O(1) trung bình; cần ID hashable, chấp nhận chi phí bộ nhớ và không dựa vào thứ tự.
12. **Khi nào `for`, khi nào `while`?** `for` khi duyệt iterable hoặc range; `while` khi lặp theo điều kiện trạng thái. Cả hai đều cần điều kiện dừng hợp lý.
13. **Iterable và iterator khác gì?** Iterable có thể tạo/cung cấp iterator qua `iter()`; iterator giữ trạng thái duyệt và cho phần tử tiếp theo qua `next()` cho đến `StopIteration`.
14. **Vì sao `0.1 + 0.2 == 0.3` có thể sai?** Sai số biểu diễn số thực nhị phân; dùng so sánh gần đúng hoặc biểu diễn thập phân theo yêu cầu.
15. **`and`, `or` có luôn trả bool không?** Không; chúng short-circuit và trả một operand. Trong `if`, giá trị trả về được đánh giá theo truthiness.
16. **Vì sao `record.get("count", 0)` chưa đủ validate?** Nó chỉ dùng default nếu key thiếu; key có `None`, string hoặc số âm vẫn cần kiểm tra theo schema.
17. **Shallow copy có bảo vệ dữ liệu lồng không?** Không hoàn toàn; object con vẫn có thể dùng chung. `deepcopy` có thể phù hợp nhưng có chi phí và ngữ nghĩa riêng.
18. **Làm sao tránh loop retry vô hạn khi gọi API?** Đặt timeout và số lần thử tối đa, chỉ retry lỗi phù hợp, backoff theo chính sách và báo lỗi khi hết lượt.

---

## 11. Bài tập tự luyện và đáp án

### Bài 1 — Slicing và bất biến

Với `items = ["a", "b", "c", "d", "e"]`, xác định `items[1:4:2]` và `items[-1]`. Giải thích `items[0] = "x"` có hợp lệ không, và `text[0] = "x"` có hợp lệ không.

**Đáp án:** `["b", "d"]`, `"e"`; list sửa phần tử được, string immutable nên gán theo index gây `TypeError`.

### Bài 2 — Lọc dữ liệu

Cho `scores = {"a": 0.9, "b": 0.4, "c": 0.8}`, tạo list các key có score **ít nhất** `0.8`, theo thứ tự duyệt của dict.

```python
scores = {"a": 0.9, "b": 0.4, "c": 0.8}
selected = []
for key, score in scores.items():
    if score >= 0.8:
        selected.append(key)
assert selected == ["a", "c"]
```

### Bài 3 — Đếm và loại trùng theo thứ tự

Viết hàm trả về các ID duy nhất theo thứ tự xuất hiện đầu tiên; không dùng `list(set(ids))` nếu cần thứ tự đó.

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

Giả định các ID hashable. Thời gian trung bình O(n), bộ nhớ bổ sung O(n); không tự quyết định đây là chính sách deduplication đúng cho mọi dữ liệu.

### Bài 4 — Kiểm thử workflow

Dùng `shopping_requirements()` ở mục 7.4, kiểm tra đủ hàng, thiếu key pantry, hệ số và dữ liệu âm:

```python
assert shopping_requirements({"pasta": 500}, {"pasta": 500}, 1) == []
assert shopping_requirements({"pasta": 500}, {}, 2) == [("pasta", 1000)]
assert shopping_requirements({"pasta": 500}, {"pasta": 600}, 2) == [("pasta", 400)]

for bad_factor in (0, -1):
    try:
        shopping_requirements({"pasta": 500}, {}, bad_factor)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid factor")

try:
    shopping_requirements({"pasta": -1}, {}, 1)
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError for negative recipe quantity")

try:
    shopping_requirements({"pasta": 1}, {"pasta": -1}, 1)
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError for negative pantry quantity")
```

Với dữ liệu đầu vào thực tế, bổ sung test sai kiểu, `None`, NaN/vô cực, đơn vị không khớp và chính sách làm tròn sau khi định nghĩa hợp đồng xử lý.

---

## 12. Checklist trước phỏng vấn

- [ ] Tự giải thích biến, object, dynamic typing, `type()`, mutable/immutable.
- [ ] Dùng thành thạo `str`, `int`, `float`, `bool`, `None` và các phép so sánh cơ bản.
- [ ] Viết đúng index, negative index, slice `[start:stop:step]` và `range()`.
- [ ] Chọn `list`, `dict`, `set`, `tuple` theo thứ tự, uniqueness, mutability và mục đích truy cập.
- [ ] Giải thích `dict.get()`, missing key, `items()` view, duplicate key và hashability.
- [ ] Viết `if` / `elif` / `else`, `for`, `while`, `break`; giải thích short-circuit và điều kiện dừng.
- [ ] Phân biệt `==` / `is`, shallow copy / alias, iterable / iterator.
- [ ] Giải được bài lọc record, đếm, loại trùng có thứ tự và kiểm tra boundary cases.
- [ ] Giải thích validation, bảo vệ dữ liệu nhạy cảm, bounded retry và giới hạn của các ví dụ minh họa.
- [ ] Ôn thêm chủ đề ngoài khóa theo job description: hàm, exception, module, môi trường Python, typing, tests, thư viện dữ liệu/ML và hệ thống LLM.

## 13. Nguồn trong thư mục

- [Chương 1 — Introduction to Python](./1.Introduction%20to%20Python/): 3 bài về Python, biến và kiểu dữ liệu.
- [Chương 2 — Working with Data Types](./2.Working%20with%20Data%20Types/): 4 bài về strings, lists, dictionaries, sets và tuples.
- [Chương 3 — Control flow and loops](./3.Control%20flow%20and%20loops/): 4 bài về điều kiện, vòng lặp và workflow.

Mỗi thư mục bài có `Transcript.txt`, `Summary.txt` và PDF slide của chương. Một số thuật ngữ hoặc ví dụ trong slide/transcript được hiệu chỉnh ở trên, đặc biệt về iterator, view của dictionary, thứ tự set và phím ngắt trong terminal.
