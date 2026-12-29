<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 进程

🤗 Datasets 提供了许多用于修改数据集的结构和内容的工具。这些工具对于整理数据集、创建附加列、在功能和格式之间进行转换等非常重要。

本指南将向您展示如何：

- 重新排序行并拆分数据集。
- 重命名和删除列，以及其他常见的列操作。
- 将处理函数应用于数据集中的每个示例。
- 连接数据集。
- 应用自定义格式转换。
- 保存并导出处理后的数据集。

有关处理其他数据集模态的更多详细信息，请查看过程音频数据集指南、过程图像数据集指南或过程文本数据集指南。

本指南中的示例使用 MRPC 数据集，但请随意加载您选择的任何数据集并继续操作！

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("nyu-mll/glue", "mrpc", split="train")
```

> [!警告]
> 本指南中的所有处理方法都会返回一个新的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象。修改不是就地完成的。覆盖之前的数据集时要小心！

## 排序、打乱、选择、拆分和分片有几个函数可用于重新排列数据集的结构。
这些函数对于仅选择所需的行、创建训练和测试分割以及将非常大的数据集分割成较小的块非常有用。

### 排序

使用 [sort()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.sort) 根据列值的数值对列值进行排序。提供的列必须与 NumPy 兼容。

```py
>>> dataset["label"][:10]
[1, 0, 1, 0, 1, 1, 0, 1, 0, 0]
>>> sorted_dataset = dataset.sort("label")
>>> sorted_dataset["label"][:10]
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
>>> sorted_dataset["label"][-10:]
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

在底层，这会创建一个根据列值排序的索引列表。
然后，该索引映射用于访问基础 Arrow 表中的正确行。

### 随机播放

[shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.shuffle) 函数随机重新排列列值。如果您想更好地控制用于洗牌数据集的算法，您可以在此函数中指定 `generator` 参数以使用不同的 `numpy.random.Generator`。

```py
>>> shuffled_dataset = sorted_dataset.shuffle(seed=42)
>>> shuffled_dataset["label"][:10]
[1, 1, 1, 0, 1, 1, 1, 1, 1, 0]
```混洗获取索引列表 `[0:len(my_dataset)]` 并将其混洗以创建索引映射。
然而，一旦您的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 有了索引映射，速度就会变慢 10 倍。
这是因为需要一个额外的步骤来使用索引映射来读取要读取的行索引，最重要的是，您不再读取连续的数据块。
要恢复速度，您需要使用 [Dataset.flatten_indices()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.flatten_indices) 再次重写磁盘上的整个数据集，这会删除索引映射。
或者，您可以切换到 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 并利用其快速近似洗牌 [IterableDataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.shuffle)：

```py
>>> iterable_dataset = dataset.to_iterable_dataset(num_shards=128)
>>> shuffled_iterable_dataset = iterable_dataset.shuffle(seed=42, buffer_size=1000)
```

### 选择并过滤

有两个选项可用于过滤数据集中的行：[select()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.select) 和 [filter()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.filter)。

- [select()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.select) 根据索引列表返回行：

```py
>>> small_dataset = dataset.select([0, 10, 20, 30, 40, 50])
>>> len(small_dataset)
6
```

- [filter()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.filter) 返回符合指定条件的行：

```py
>>> start_with_ar = dataset.filter(lambda example: example["sentence1"].startswith("Ar"))
>>> len(start_with_ar)
6
>>> start_with_ar["sentence1"]
['Around 0335 GMT , Tab shares were up 19 cents , or 4.4 % , at A $ 4.56 , having earlier set a record high of A $ 4.57 .',
'Arison said Mann may have been one of the pioneers of the world music movement and he had a deep love of Brazilian music .',
'Arts helped coach the youth on an eighth-grade football team at Lombardi Middle School in Green Bay .',
'Around 9 : 00 a.m. EDT ( 1300 GMT ) , the euro was at $ 1.1566 against the dollar , up 0.07 percent on the day .',
"Arguing that the case was an isolated example , Canada has threatened a trade backlash if Tokyo 's ban is not justified on scientific grounds .",
'Artists are worried the plan would harm those who need help most - performers who have a difficult time lining up shows .'
]
```

如果设置`with_indices=True`，[filter()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.filter)还可以按索引过滤：

```py
>>> even_dataset = dataset.filter(lambda example, idx: idx % 2 == 0, with_indices=True)
>>> len(even_dataset)
1834
>>> len(dataset) / 2
1834.0
```

除非要保留的索引列表是连续的，否则这些方法还会在幕后创建索引映射。

＃＃＃ 分裂如果您的数据集还没有训练和测试分割，则 [train_test_split()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.train_test_split) 函数会创建它们。这允许您调整每个分割中样本的相对比例或绝对数量。在下面的示例中，使用 `test_size` 参数创建一个占原始数据集 10% 的测试分割：

```py
>>> dataset.train_test_split(test_size=0.1)
{'train': Dataset(schema: {'sentence1': 'string', 'sentence2': 'string', 'label': 'int64', 'idx': 'int32'}, num_rows: 3301),
'test': Dataset(schema: {'sentence1': 'string', 'sentence2': 'string', 'label': 'int64', 'idx': 'int32'}, num_rows: 367)}
>>> 0.1 * len(dataset)
366.8
```

默认情况下，分割是随机排列的，但您可以设置 `shuffle=False` 来防止随机排列。

### 碎片

🤗 数据集支持分片，将非常大的数据集划分为预定义数量的块。在[shard()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.shard)中指定`num_shards`参数来确定将数据集拆分成的分片数量。您还需要通过 `index` 参数提供想要返回的分片。

例如，[stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)数据集有 25000 个示例：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("stanfordnlp/imdb", split="train")
>>> print(dataset)
Dataset({
    features: ['text', 'label'],
    num_rows: 25000
})
```

将数据集分片为四个块后，第一个分片将只有 6250 个示例：

```py
>>> dataset.shard(num_shards=4, index=0)
Dataset({
    features: ['text', 'label'],
    num_rows: 6250
})
>>> print(25000/4)
6250.0
```

## 重命名、删除、投射和展平

以下函数允许您修改数据集的列。这些函数对于重命名或删除列、将列更改为一组新功能以及展平嵌套列结构非常有用。

### 重命名当您需要重命名数据集中的列时，请使用 [rename_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.rename_column)。与原始列关联的要素实际上被移动到新列名称下，而不是仅仅就地替换原始列。

为 [rename_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.rename_column) 提供原始列的名称和新列的名称：

```py
>>> dataset
Dataset({
    features: ['sentence1', 'sentence2', 'label', 'idx'],
    num_rows: 3668
})
>>> dataset = dataset.rename_column("sentence1", "sentenceA")
>>> dataset = dataset.rename_column("sentence2", "sentenceB")
>>> dataset
Dataset({
    features: ['sentenceA', 'sentenceB', 'label', 'idx'],
    num_rows: 3668
})
```

### 删除

当您需要删除一列或多列时，请向 [remove_columns()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.remove_columns) 函数提供要删除的列名称。通过提供列名称列表来删除多个列：

```py
>>> dataset = dataset.remove_columns("label")
>>> dataset
Dataset({
    features: ['sentence1', 'sentence2', 'idx'],
    num_rows: 3668
})
>>> dataset = dataset.remove_columns(["sentence1", "sentence2"])
>>> dataset
Dataset({
    features: ['idx'],
    num_rows: 3668
})
```

相反，[select_columns()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.select_columns) 选择保留一列或多列并删除其余列。此函数采用一个或一系列列名称：

```py
>>> dataset
Dataset({
    features: ['sentence1', 'sentence2', 'label', 'idx'],
    num_rows: 3668
})
>>> dataset = dataset.select_columns(['sentence1', 'sentence2', 'idx'])
>>> dataset
Dataset({
    features: ['sentence1', 'sentence2', 'idx'],
    num_rows: 3668
})
>>> dataset = dataset.select_columns('idx')
>>> dataset
Dataset({
    features: ['idx'],
    num_rows: 3668
})
```

### 演员

[cast()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast)函数转换一列或多列的特征类型。该函数接受新的 [Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features) 作为其参数。下面的示例演示了如何更改 [ClassLabel](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.ClassLabel) 和 [Value](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Value) 功能：

```py
>>> dataset.features
{'sentence1': Value('string'),
'sentence2': Value('string'),
'label': ClassLabel(names=['not_equivalent', 'equivalent']),
'idx': Value('int32')}

>>> from datasets import ClassLabel, Value
>>> new_features = dataset.features.copy()
>>> new_features["label"] = ClassLabel(names=["negative", "positive"])
>>> new_features["idx"] = Value("int64")
>>> dataset = dataset.cast(new_features)
>>> dataset.features
{'sentence1': Value('string'),
'sentence2': Value('string'),
'label': ClassLabel(names=['negative', 'positive']),
'idx': Value('int64')}
```

> [!提示]
> 仅当原始要素类型和新要素类型兼容时，转换才有效。例如，如果原始列仅包含 1 和 0，您可以将要素类型为 `Value("int32")` 的列转换为 `Value("bool")`。使用[cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column)函数更改单列的要素类型。将列名称及其新特征类型作为参数传递：

```py
>>> dataset.features
{'audio': Audio(sampling_rate=44100, mono=True)}

>>> dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
>>> dataset.features
{'audio': Audio(sampling_rate=16000, mono=True)}
```

### 压平

有时，列可以是多种类型的嵌套结构。看一下 SQuAD 数据集中的嵌套结构：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("rajpurkar/squad", split="train")
>>> dataset.features
{'id': Value('string'),
 'title': Value('string'),
 'context': Value('string'),
 'question': Value('string'),
 'answers': {'text': List(Value('string')),
  'answer_start': List(Value('int32'))}}
```

`answers`字段包含两个子字段：`text`和`answer_start`。使用 [flatten()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.flatten) 函数将子字段提取到它们自己的单独列中：

```py
>>> flat_dataset = dataset.flatten()
>>> flat_dataset
Dataset({
    features: ['id', 'title', 'context', 'question', 'answers.text', 'answers.answer_start'],
 num_rows: 87599
})
```

请注意，子字段现在是它们自己的独立列：`answers.text` 和 `answers.answer_start`。

## 地图

🤗 数据集的一些更强大的应用来自于使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数。 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)的主要目的是加速处理功能。它允许您独立或批量地将处理函数应用于数据集中的每个示例。该函数甚至可以创建新的行和列。

在以下示例中，为数据集中的每个 `sentence1` 值添加 `'My sentence: '` 前缀。

首先创建一个函数，将 `'My sentence: '` 添加到每个句子的开头。该函数需要接受并输出一个`dict`：

```py
>>> def add_prefix(example):
...     example["sentence1"] = 'My sentence: ' + example["sentence1"]
...     return example
```

现在使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 将 `add_prefix` 函数应用于整个数据集：

```py
>>> updated_dataset = small_dataset.map(add_prefix)
>>> updated_dataset["sentence1"][:5]
['My sentence: Amrozi accused his brother , whom he called " the witness " , of deliberately distorting his evidence .',
"My sentence: Yucaipa owned Dominick 's before selling the chain to Safeway in 1998 for $ 2.5 billion .",
'My sentence: They had published an advertisement on the Internet on June 10 , offering the cargo for sale , he added .',
'My sentence: Around 0335 GMT , Tab shares were up 19 cents , or 4.4 % , at A $ 4.56 , having earlier set a record high of A $ 4.57 .',
]
```让我们看另一个示例，只不过这次您将删除带有 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 的列。当您删除列时，只有在将示例提供给映射函数后才会删除该列。这允许映射函数在删除列之前使用它们的内容。

使用[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)中的`remove_columns`参数指定要删除的列：

```py
>>> updated_dataset = dataset.map(lambda example: {"new_sentence": example["sentence1"]}, remove_columns=["sentence1"])
>>> updated_dataset.column_names
['sentence2', 'label', 'idx', 'new_sentence']
```

> [!提示]
> 🤗 Datasets 还有一个 [remove_columns()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.remove_columns) 函数，速度更快，因为它不会复制其余列的数据。

如果设置 `with_indices=True`，您还可以将 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 与索引一起使用。下面的示例将索引添加到每个句子的开头：

```py
>>> updated_dataset = dataset.map(lambda example, idx: {"sentence2": f"{idx}: " + example["sentence2"]}, with_indices=True)
>>> updated_dataset["sentence2"][:5]
['0: Referring to him as only " the witness " , Amrozi accused his brother of deliberately distorting his evidence .',
 "1: Yucaipa bought Dominick 's in 1995 for $ 693 million and sold it to Safeway for $ 1.8 billion in 1998 .",
 "2: On June 10 , the ship 's owners had published an advertisement on the Internet , offering the explosives for sale .",
 '3: Tab shares jumped 20 cents , or 4.6 % , to set a record closing high at A $ 4.57 .',
 '4: PG & E Corp. shares jumped $ 1.63 or 8 percent to $ 21.03 on the New York Stock Exchange on Friday .'
]
```

### 多处理

多处理通过 CPU 上的并行进程显着加快处理速度。设置[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)中的`num_proc`参数来设置要使用的进程数：

```py
>>> updated_dataset = dataset.map(lambda example, idx: {"sentence2": f"{idx}: " + example["sentence2"]}, with_indices=True, num_proc=4)
```

如果您设置 `with_rank=True`，[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 也适用于进程的等级。这类似于 `with_indices` 参数。如果映射函数中的 `with_rank` 参数已经存在，则该参数位于 `index` 之后。

```py
>>> import torch
>>> from multiprocess import set_start_method
>>> from transformers import AutoTokenizer, AutoModelForCausalLM
>>> from datasets import load_dataset
>>>
>>> # Get an example dataset
>>> dataset = load_dataset("fka/awesome-chatgpt-prompts", split="train")
>>>
>>> # Get an example model and its tokenizer
>>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen1.5-0.5B-Chat").eval()
>>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen1.5-0.5B-Chat")
>>>
>>> def gpu_computation(batch, rank):
...     # Move the model on the right GPU if it's not there already
...     device = f"cuda:{(rank or 0) % torch.cuda.device_count()}"
...     model.to(device)
...
...     # Your big GPU call goes here, for example:
...     chats = [[
...         {"role": "system", "content": "You are a helpful assistant."},
...         {"role": "user", "content": prompt}
...     ] for prompt in batch["prompt"]]
...     texts = [tokenizer.apply_chat_template(
...         chat,
...         tokenize=False,
...         add_generation_prompt=True
...     ) for chat in chats]
...     model_inputs = tokenizer(texts, padding=True, return_tensors="pt").to(device)
...     with torch.no_grad():
...         outputs = model.generate(**model_inputs, max_new_tokens=512)
...     batch["output"] = tokenizer.batch_decode(outputs, skip_special_tokens=True)
...     return batch
>>>
>>> if __name__ == "__main__":
...     set_start_method("spawn")
...     updated_dataset = dataset.map(
...         gpu_computation,
...         batched=True,
...         batch_size=16,
...         with_rank=True,
...         num_proc=torch.cuda.device_count(),  # one process per GPU
...     )
```

Rank 的主要用例是跨多个 GPU 并行计算。这就需要设置`multiprocess.set_start_method("spawn")`。如果不这样做，您将收到以下 CUDA 错误：

```bash
RuntimeError: Cannot re-initialize CUDA in forked subprocess. To use CUDA with multiprocessing, you must use the 'spawn' start method.
```### 批处理

[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数支持批量处理示例。通过设置`batched=True`来批量操作。默认批量大小为 1000，但您可以使用 `batch_size` 参数进行调整。批处理可以实现有趣的应用，例如将长句子分割成较短的块和数据增强。

#### 分割长示例

当示例太长时，您可能需要将它们分成几个较小的块。首先创建一个函数：

1. 将 `sentence1` 字段拆分为 50 个字符的块。

2. 将所有块堆叠在一起以创建新数据集。

```py
>>> def chunk_examples(examples):
...     chunks = []
...     for sentence in examples["sentence1"]:
...         chunks += [sentence[i:i + 50] for i in range(0, len(sentence), 50)]
...     return {"chunks": chunks}
```

使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 应用该函数：

```py
>>> chunked_dataset = dataset.map(chunk_examples, batched=True, remove_columns=dataset.column_names)
>>> chunked_dataset[:10]
{'chunks': ['Amrozi accused his brother , whom he called " the ',
            'witness " , of deliberately distorting his evidenc',
            'e .',
            "Yucaipa owned Dominick 's before selling the chain",
            ' to Safeway in 1998 for $ 2.5 billion .',
            'They had published an advertisement on the Interne',
            't on June 10 , offering the cargo for sale , he ad',
            'ded .',
            'Around 0335 GMT , Tab shares were up 19 cents , or',
            ' 4.4 % , at A $ 4.56 , having earlier set a record']}
```

请注意现在句子是如何分割成较短的块的，并且数据集中有更多的行。

```py
>>> dataset
Dataset({
 features: ['sentence1', 'sentence2', 'label', 'idx'],
 num_rows: 3668
})
>>> chunked_dataset
Dataset({
    features: ['chunks'],
    num_rows: 10470
})
```

#### 数据增强

[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数也可用于数据增强。以下示例为句子中的屏蔽标记生成附加单词。

在🤗变形金刚的[FillMaskPipeline](https://huggingface.co/transformers/main_classes/pipelines#transformers.FillMaskPipeline)中加载并使用[RoBERTA](https://huggingface.co/roberta-base)模型：

```py
>>> from random import randint
>>> from transformers import pipeline

>>> fillmask = pipeline("fill-mask", model="roberta-base")
>>> mask_token = REDACTED
>>> smaller_dataset = dataset.filter(lambda e, i: i<100, with_indices=True)
```

创建一个函数来随机选择要在句子中屏蔽的单词。该函数还应返回原始句子和 RoBERTA 生成的前两个替换句子。

```py
>>> def augment_data(examples):
...     outputs = []
...     for sentence in examples["sentence1"]:
...         words = sentence.split(' ')
...         K = randint(1, len(words)-1)
...         masked_sentence = " ".join(words[:K]  + [mask_token] + words[K+1:])
...         predictions = fillmask(masked_sentence)
...         augmented_sequences = [predictions[i]["sequence"] for i in range(3)]
...         outputs += [sentence] + augmented_sequences
...
...     return {"data": outputs}
```使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 将函数应用于整个数据集：

```py
>>> augmented_dataset = smaller_dataset.map(augment_data, batched=True, remove_columns=dataset.column_names, batch_size=8)
>>> augmented_dataset[:9]["data"]
['Amrozi accused his brother , whom he called " the witness " , of deliberately distorting his evidence .',
 'Amrozi accused his brother, whom he called " the witness ", of deliberately withholding his evidence.',
 'Amrozi accused his brother, whom he called " the witness ", of deliberately suppressing his evidence.',
 'Amrozi accused his brother, whom he called " the witness ", of deliberately destroying his evidence.',
 "Yucaipa owned Dominick 's before selling the chain to Safeway in 1998 for $ 2.5 billion .",
 'Yucaipa owned Dominick Stores before selling the chain to Safeway in 1998 for $ 2.5 billion.',
 "Yucaipa owned Dominick's before selling the chain to Safeway in 1998 for $ 2.5 billion.",
 'Yucaipa owned Dominick Pizza before selling the chain to Safeway in 1998 for $ 2.5 billion.'
]
```

对于每个原始句子，RoBERTA 用三个替代词增强了一个随机单词。原词`distorting`由`withholding`、`suppressing`、`destroying`补充。

### 异步处理

异步函数对于并行调用 API 端点非常有用，例如下载图像等内容或调用模型端点。

您可以使用 `async` 和 `await` 关键字定义异步函数，以下是从 Hugging Face 调用聊天模型的示例函数：

```python
>>> import aiohttp
>>> import asyncio
>>> from huggingface_hub import get_token
>>> sem = asyncio.Semaphore(20)  # max number of simultaneous queries
>>> async def query_model(model, prompt):
...     api_url = f"https://api-inference.huggingface.co/models/{model}/v1/chat/completions"
...     headers = {"Authorization": f"Bearer {get_token()}", "Content-Type": "application/json"}
...     json = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 20, "seed": 42}
...     async with sem, aiohttp.ClientSession() as session, session.post(api_url, headers=headers, json=json) as response:
...         output = await response.json()
...         return {"Output": output["choices"][0]["message"]["content"]}
```

异步函数并行运行，这大大加快了进程。如果按顺序运行相同的代码，则需要花费更多时间，因为它在等待模型响应时不执行任何操作。例如，当您的函数必须等待 API 的响应，或者下载数据并且可能需要一些时间时，通常建议使用 `async` / `await`。

请注意`Semaphore`的存在：它设置可以并行运行的最大查询数。建议调用API时使用`Semaphore`，以避免速率限制错误。让我们用它来调用 [microsoft/Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) 模型，并要求它返回 [Maxwell-Jia/AIME_2024](https://huggingface.co/Maxwell-Jia/AIME_2024) 数据集中每个数学问题的主要主题：

````python
>>> from datasets import load_dataset
>>> ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
>>> model = "microsoft/Phi-3-mini-4k-instruct"
>>> prompt = 'What is this text mainly about ? Here is the text:\n\n```\n{问题}\n```\n\nReply using one or two words max, e.g. "The main topic is Linear Algebra".'
>>> async def get_topic(example):
...     return await query_model(model, prompt.format(Problem=example['Problem']))
>>> ds = ds.map(get_topic)
>>> ds[0]
{'ID': '2024-II-4',
 'Problem': 'Let $x,y$ and $z$ be positive real numbers that...',
 'Solution': 'Denote $\\log_2(x) = a$, $\\log_2(y) = b$, and...,
 'Answer': 33,
 'Output': 'The main topic is Logarithms.'}
````

在这里，[Dataset.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)异步运行许多`get_topic`函数，因此它不必等待每个模型响应，这将花费大量时间来顺序执行。

默认情况下，[Dataset.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)最多并行运行一千个地图函数，因此不要忘记设置可以与`Semaphore`并行运行的API调用的最大数量，否则模型可能会返回速率限制错误或过载。对于高级用例，您可以在 `datasets.config` 中更改最大并行查询数。

### 处理多个分割

许多数据集都有可以与 [DatasetDict.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.map) 同时处理的分割。例如，将训练和测试中的 `sentence1` 字段标记化：

```py
>>> from datasets import load_dataset

# load all the splits
>>> dataset = load_dataset('nyu-mll/glue', 'mrpc')
>>> encoded_dataset = dataset.map(lambda examples: tokenizer(examples["sentence1"]), batched=True)
>>> encoded_dataset["train"][0]
{'sentence1': 'Amrozi accused his brother , whom he called " the witness " , of deliberately distorting his evidence .',
'sentence2': 'Referring to him as only " the witness " , Amrozi accused his brother of deliberately distorting his evidence .',
'label': 1,
'idx': 0,
'input_ids': [  101,  7277,  2180,  5303,  4806,  1117,  1711,   117,  2292, 1119,  1270,   107,  1103,  7737,   107,   117,  1104,  9938, 4267, 12223, 21811,  1117,  2554,   119,   102],
'token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
'attention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
}
```

### 分布式使用

当您在分布式环境中使用[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)时，您还应该使用[torch.distributed.barrier](https://pytorch.org/docs/stable/distributed?highlight=barrier#torch.distributed.barrier)。这确保主进程执行映射，而其他进程加载结果，从而避免重复工作。

以下示例展示了如何使用 `torch.distributed.barrier` 来同步进程：

```py
>>> from datasets import Dataset
>>> import torch.distributed

>>> dataset1 = Dataset.from_dict({"a": [0, 1, 2]})

>>> if training_args.local_rank > 0:
...     print("Waiting for main process to perform the mapping")
...     torch.distributed.barrier()

>>> dataset2 = dataset1.map(lambda x: {"a": x["a"] + 1})

>>> if training_args.local_rank == 0:
...     print("Loading results from main process")
...     torch.distributed.barrier()
```

## 批次`batch()` 方法允许您将数据集中的样本分组。当您想要创建批量数据用于训练或评估时，尤其是在使用深度学习模型时，这特别有用。

以下是如何使用 `batch()` 方法的示例：

```python
>>> from datasets import load_dataset
>>> dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> batched_dataset = dataset.batch(batch_size=4)
>>> batched_dataset[0]
{'text': ['the rock is destined to be the 21st century\'s new " conan " and that he\'s going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .',
        'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson\'s expanded vision of j . r . r . tolkien\'s middle-earth .',
        'effective but too-tepid biopic',
        'if you sometimes like to go to the movies to have fun , wasabi is a good place to start .'],
'label': [1, 1, 1, 1]}
```

`batch()`方法接受以下参数：

- `batch_size` (`int`)：每批次的样本数量。
- `drop_last_batch`（`bool`，默认为`False`）：如果数据集大小不能被批次大小整除，是否删除最后一个不完整的批次。
- `num_proc`（`int`，可选，默认为`None`）：用于多处理的进程数。如果 None，则不使用多重处理。这可以显着加快大型数据集的批处理速度。

请注意，`Dataset.batch()`返回一个新的[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)，其中每个项目都是来自原始数据集的一批多个样本。如果你想批量处理数据，你应该直接使用批处理的[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)，它将函数应用于批处理，但输出数据集是非批处理的。

## 连接

如果单独的数据集共享相同的列类型，则可以将它们连接起来。使用 [concatenate_datasets()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.concatenate_datasets) 连接数据集：

```py
>>> from datasets import concatenate_datasets, load_dataset

>>> stories = load_dataset("ajibawa-2023/General-Stories-Collection", split="train")
>>> stories = stories.select_columns(["text"])  # only keep the 'text' column
>>> wiki = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")
>>> wiki = wiki.select_columns(["text"])  # only keep the 'text' column

>>> assert stories.features.type == wiki.features.type
>>> bert_dataset = concatenate_datasets([stories, wiki])
```您还可以通过设置 `axis=1` 水平连接两个数据集，只要数据集具有相同的行数即可：

```py
>>> from datasets import Dataset
>>> stories_ids = Dataset.from_dict({"ids": list(range(len(stories)))})
>>> stories_with_ids = concatenate_datasets([stories, stories_ids], axis=1)
```

### 交错

您还可以通过交替使用每个数据集的示例来将多个数据集混合在一起，以创建一个新的数据集。这称为 _interleaving_，由 [interleave_datasets()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.interleave_datasets) 函数启用。 [interleave_datasets()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.interleave_datasets) 和 [concatenate_datasets()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.concatenate_datasets) 都适用于常规 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 和 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 对象。
有关如何交错 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 对象的示例，请参阅 [Stream](./stream#interleave) 指南。

您可以为每个原始数据集定义采样概率，以指定如何交错数据集。
在这种情况下，新数据集是通过从随机数据集中逐一获取示例来构建的，直到其中一个数据集用完样本为止。

```py
>>> from datasets import Dataset, interleave_datasets
>>> seed = 42
>>> probabilities = [0.3, 0.5, 0.2]
>>> d1 = Dataset.from_dict({"a": [0, 1, 2]})
>>> d2 = Dataset.from_dict({"a": [10, 11, 12, 13]})
>>> d3 = Dataset.from_dict({"a": [20, 21, 22]})
>>> dataset = interleave_datasets([d1, d2, d3], probabilities=probabilities, seed=seed)
>>> dataset["a"]
[10, 11, 20, 12, 0, 21, 13]
```您还可以指定 `stopping_strategy`。默认策略`first_exhausted`是一种二次采样策略，即一旦其中一个数据集用完样本，数据集构建就会停止。
您可以指定`stopping_strategy=all_exhausted`来执行过采样策略。在这种情况下，一旦每个数据集中的每个样本被添加至少一次，数据集构建就会停止。实际上，这意味着如果数据集耗尽，它将返回到该数据集的开头，直到达到停止标准。
请注意，如果未指定采样概率，则新数据集将具有 `max_length_datasets*nb_dataset samples`。
还有`stopping_strategy=all_exhausted_without_replacement`来确保每个样本都被恰好看到一次。

```py
>>> d1 = Dataset.from_dict({"a": [0, 1, 2]})
>>> d2 = Dataset.from_dict({"a": [10, 11, 12, 13]})
>>> d3 = Dataset.from_dict({"a": [20, 21, 22]})
>>> dataset = interleave_datasets([d1, d2, d3], stopping_strategy="all_exhausted")
>>> dataset["a"]
[0, 10, 20, 1, 11, 21, 2, 12, 22, 0, 13, 20]
```

## 格式

[with_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.with_format) 函数更改列的格式以与一些常见的数据格式兼容。在 `type` 参数中指定您想要的输出。您还可以使用 `columns=` 选择要设置格式的列。格式化是即时应用的。

例如，通过设置 `type="torch"` 创建 PyTorch 张量：

```py
>>> dataset = dataset.with_format(type="torch")
```

[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format) 函数还会更改列的格式，只不过它就地运行：

```py
>>> dataset.set_format(type="torch")
```

如果需要将数据集重置为原始格式，请将格式设置为`None`（或使用[reset_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.reset_format)）：```py
>>> dataset.format
{'type': 'torch', 'format_kwargs': {}, 'columns': [...], 'output_all_columns': False}
>>> dataset = dataset.with_format(None)
>>> dataset.format
{'type': None, 'format_kwargs': {}, 'columns': [...], 'output_all_columns': False}
```

### 张量格式

支持多种张量或数组格式。通常建议使用这些格式，而不是手动将数据集的输出转换为张量或数组，以避免不必要的数据复制并加速数据加载。

以下是支持的张量或数组格式的列表：

- NumPy：格式名称为“numpy”，更多信息请参见[Using Datasets with NumPy](use_with_numpy)
- PyTorch：格式名称为“torch”，更多信息请参见[Using Datasets with PyTorch](use_with_pytorch)
- TensorFlow：格式名称为“tensorflow”，更多信息请参见[Using Datasets with TensorFlow](use_with_tensorflow)
- JAX：格式名称为“jax”，更多信息请参见[Using Datasets with JAX](use_with_jax)

> [!提示]
> 查看 [Using Datasets with TensorFlow](use_with_tensorflow#using-totfdataset) 指南，了解有关如何高效创建 TensorFlow 数据集的更多详细信息。

当数据集格式化为张量或数组格式时，所有数据都格式化为张量或数组（不支持的类型除外，例如 PyTorch 的字符串）：

```python
>>> ds = Dataset.from_dict({"text": ["foo", "bar"], "tokens": [[0, 1, 2], [3, 4, 5]]})
>>> ds = ds.with_format("torch")
>>> ds[0]
{'text': 'foo', 'tokens': tensor([0, 1, 2])}
>>> ds[:2]
{'text': ['foo', 'bar'],
 'tokens': tensor([[0, 1, 2],
         [3, 4, 5]])}
```

### 表格格式

您可以使用数据帧或表格式来优化数据加载和数据处理，因为它们通常提供以低级语言编写的零复制操作和转换。

以下是支持的数据帧或表格格式的列表：- Pandas：格式名称为“pandas”，更多信息请参见[Using Datasets with Pandas](use_with_pandas)
- Polars：格式名称为“polars”，更多信息请参见[Using Datasets with Polars](use_with_polars)
- PyArrow：格式名称为“arrow”，更多信息请参见[Using Datasets with PyArrow](use_with_tensorflow)

当数据集格式化为数据框或表格格式时，每个数据集行或批量行将格式化为数据框或表格，数据集列将格式化为系列或数组：

```python
>>> ds = Dataset.from_dict({"text": ["foo", "bar"], "label": [0, 1]})
>>> ds = ds.with_format("pandas")
>>> ds[:2]
  text  label
0  foo      0
1  bar      1
```

这些格式可以通过避免数据复制来更快地迭代数据，并且还可以在 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 或 [filter()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.filter) 中实现更快的数据处理：

```python
>>> ds = ds.map(lambda df: df.assign(upper_text=df.text.str.upper()), batched=True)
>>> ds[:2]
  text  label upper_text
0  foo      0        FOO
1  bar      1        BAR
```

### 自定义格式转换

[with_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.with_transform) 函数即时应用自定义格式转换。此函数替换任何先前指定的格式。例如，您可以使用此函数动态标记和填充标记。仅在访问示例时才应用标记化：

```py
>>> from transformers import AutoTokenizer

>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
>>> def encode(batch):
...     return tokenizer(batch["sentence1"], batch["sentence2"], padding="longest", truncation=True, max_length=512, return_tensors="pt")
>>> dataset = dataset.with_transform(encode)
>>> dataset.format
{'type': 'custom', 'format_kwargs': {'transform': <function __main__.encode(batch)>}, 'columns': ['idx', 'label', 'sentence1', 'sentence2'], 'output_all_columns': False}
```

还有 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) ，它执行相同的操作，但就地运行。

您还可以使用[with_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.with_transform)函数对[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)进行自定义解码。

下面的示例使用 [⟦T122⟧](http://pydub.com/) 包作为 `torchcodec` 解码的替代方案：

```py
>>> import numpy as np
>>> from pydub import AudioSegment

>>> audio_dataset_amr = Dataset.from_dict({"audio": ["audio_samples/audio.amr"]})

>>> def decode_audio_with_pydub(batch, sampling_rate=16_000):
...     def pydub_decode_file(audio_path):
...         sound = AudioSegment.from_file(audio_path)
...         if sound.frame_rate != sampling_rate:
...             sound = sound.set_frame_rate(sampling_rate)
...         channel_sounds = sound.split_to_mono()
...         samples = [s.get_array_of_samples() for s in channel_sounds]
...         fp_arr = np.array(samples).T.astype(np.float32)
...         fp_arr /= np.iinfo(samples[0].typecode).max
...         return fp_arr
...
...     batch["audio"] = [pydub_decode_file(audio_path) for audio_path in batch["audio"]]
...     return batch

>>> audio_dataset_amr.set_transform(decode_audio_with_pydub)
```

## 保存

数据集准备好后，您可以将其保存为 Parquet 格式的 Hugging Face 数据集，并稍后通过 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 重复使用。通过在 Hugging Face 上提供您希望保存到的数据集存储库的名称来保存数据集到 [push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.push_to_hub)：

```python
encoded_dataset.push_to_hub("username/my_dataset")
```

您可以使用多个进程并行上传。如果您想加快该过程，这尤其有用：

```python
dataset.push_to_hub("username/my_dataset", num_proc=8)
```

使用 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数重新加载数据集（无论是否处于流模式）：

```python
from datasets import load_dataset
reloaded_dataset = load_dataset("username/my_dataset", streaming=True)
```

或者，您可以将其以 Arrow 格式本地保存在磁盘上。与 Parquet 相比，Arrow 是未压缩的，这使得重新加载速度更快，这非常适合在磁盘和临时缓存上本地使用。但由于它较大且元数据较少，因此上传/下载/查询速度比 Parquet 慢，并且不太适合长期存储。

使用 [save_to_disk()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.save_to_disk) 和 [load_from_disk()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_from_disk) 函数从磁盘重新加载数据集：

```py
>>> encoded_dataset.save_to_disk("path/of/my/dataset/directory")
>>> # later
>>> from datasets import load_from_disk
>>> reloaded_dataset = load_from_disk("path/of/my/dataset/directory")
```

## 导出

🤗 数据集也支持导出，因此您可以在其他应用程序中使用您的数据集。下表显示了当前支持的导出文件格式：|文件类型 |导出方式 |
| ------------------------ | -------------------------------------------------------------------------------- |
| CSV | [Dataset.to_csv()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.to_csv) |
| JSON | [Dataset.to_json()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.to_json) |
|实木复合地板| [Dataset.to_parquet()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.to_parquet) |
| SQL | [Dataset.to_sql()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.to_sql) |
|内存中的 Python 对象 | [Dataset.to_pandas()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.to_pandas)、`Dataset.to_polars()` 或 [Dataset.to_dict()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.to_dict) |

例如，将数据集导出到 CSV 文件，如下所示：

```py
>>> encoded_dataset.to_csv("path/of/my/dataset.csv")
```

使用 `hf://` 路径导出到 Hugging Face 上的 [Dataset repository](https://huggingface.co/docs/hub/datasets-overview) 或 [Storage Bucket](https://huggingface.co/docs/hub/storage-buckets)：

```py
>>> encoded_dataset.to_csv("hf://datasets/username/dataset_name/path/of/my/dataset.csv")
>>> encoded_dataset.to_csv("hf://buckets/username/raw_data_bucket/path/of/my/dataset.csv")
```

### 创建文档数据集
https://huggingface.co/docs/datasets/v5.2.0/document_dataset.md