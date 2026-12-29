<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 表类

每个 `Dataset` 对象都由 PyArrow Table 支持。
表可以从磁盘（内存映射）或内存中加载。
有多种Table类型可用，它们都继承自[table.Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)。

## 表[[数据集.表.表]]

#### datasets.table.Table[[datasets.table.Table]]

```python
datasets.table.Table(table: Table)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L210)

使用组合包装 pyarrow Table。
这是 `InMemoryTable`、`MemoryMappedTable` 和 `ConcatenationTable` 的基类。

它实现了 pyarrow Table 类的所有基本属性/方法，除了
表转换：`slice、filter、flatten、combine_chunks、cast、add_column、
追加列、删除列、设置列、重命名列` and `drop`。

这些方法的实现对于子类是不同的。

#### 验证[[datasets.table.Table.validate]]

```python
validate(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L235)

**参数：**

full（`bool`，默认为`False`）：如果`True`，则运行昂贵的检查，否则仅运行便宜的检查。

**加薪：** ``pa.lib.ArrowInvalid``

- ``pa.lib.ArrowInvalid`` -- 如果验证失败

执行验证检查。  如果验证失败，则会引发异常。

默认情况下，仅运行廉价的验证检查。  通票`full=True`
进行彻底的验证检查（可能`O(n)`）。

#### 等于[[datasets.table.Table.equals]]

```python
equals(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L251)**参数：**

其他 ([Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)) ：要比较的表。

check_metadata `bool`，默认为 `False`) ：是否还应该检查模式元数据相等性。

**返回：** `bool`

检查两个表的内容是否相等。

#### to_batches[[datasets.table.Table.to_batches]]

```python
to_batches(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L268)

**参数：**

max_chunksize（`int`，默认为`None`）：`RecordBatch`块的最大大小。根据各个列的块布局，各个块可能会更小。

**退货：**

`List[pyarrow.RecordBatch]`

将 Table 转换为（连续）`RecordBatch` 对象的列表。

#### to_pydict[[datasets.table.Table.to_pydict]]

```python
to_pydict(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L282)

**返回：** `dict`

将表转换为 `dict` 或 `OrderedDict`。

#### to_pandas[[datasets.table.Table.to_pandas]]

```python
to_pandas(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L300)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于分配的箭头内存池。使用默认内存池不通过。

strings_to_categorical（`bool`，默认为`False`）：将字符串（UTF8）和二进制类型编码为`pandas.Categorical`。

类别（`list`，默认为`empty`）：应作为`pandas.Categorical`返回的字段列表。仅适用于类似表的数据结构。Zero_copy_only（`bool`，默认为`False`）：如果此函数调用需要复制基础数据，则引发`ArrowException`。

integer_object_nulls（`bool`，默认为`False`）：将带有空值的整数转换为对象。

date_as_object（`bool`，默认为`True`）：将日期转换为对象。如果`False`，则转换为`datetime64[ns]` dtype。

timestamp_as_object (`bool`，默认为 `False`) ：将非纳秒时间戳 (`np.datetime64`) 转换为对象。如果您的时间戳不适合纳秒时间戳的正常日期范围 (1678 CE-2262 CE)，这非常有用。如果`False`，则所有时间戳都转换为`datetime64[ns]` dtype。

use_threads (`bool`，默认为`True`) ：是否使用多个线程并行转换。

deduplicate_objects（`bool`，默认为`False`）：创建Python对象时不要创建多个副本，以节省内存使用。转换会比较慢。

ignore_metadata（`bool`，默认为`False`）：如果`True`，请勿使用“pandas”元数据来重建 DataFrame 索引（如果存在）。安全（`bool`，默认为`True`）：对于某些数据类型，需要进行强制转换才能将数据存储在 pandas DataFrame 或 Series 中（例如，时间戳在 pandas 中始终存储为纳秒）。该选项控制是否安全转换。

split_blocks（`bool`，默认为`False`）：如果`True`，则在从`RecordBatch`或`Table`创建pandas.DataFrame时为每一列生成一个内部“块”。虽然这可以暂时减少内存，但请注意，各种 pandas 操作可能会触发“合并”，这可能会导致内存使用量激增。

self_destruct（`bool`，默认为`False`）：实验：如果`True`，则在将 Arrow 对象转换为 pandas 时尝试释放原始 Arrow 内存。如果您在使用此选项调用 `to_pandas` 后使用该对象，它将导致您的程序崩溃。types_mapper（`function`，默认为`None`）：将 pyarrow DataType 映射到 pandas `ExtensionDtype` 的函数。这可用于覆盖默认的 pandas 类型，以转换内置 pyarrow 类型或在表模式中缺少 `pandas_metadata` 时。该函数接收 pyarrow DataType，并且如果应对该类型使用默认转换，则预计返回 pandas `ExtensionDtype` 或 `None`。如果您有字典映射，则可以将 `dict.get` 作为函数传递。

**返回：** `pandas.Series` 或 `pandas.DataFrame`

`pandas.Series` 或 `pandas.DataFrame` 取决于对象类型

根据需要转换为与 pandas 兼容的 NumPy 数组或 DataFrame。

#### to_string[[datasets.table.Table.to_string]]

```python
to_string(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L362)

#### 字段[[数据集.表.表.字段]]

```python
field(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L381)

**参数：**

i (`Union[int, str]`) ：要检索的字段的索引或名称。

**退货：**

`pyarrow.Field`

按列名称或数字索引选择架构字段。

#### 列[[数据集.表.表.列]]

```python
column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L394)

**参数：**

i (`Union[int, str]`) ：要检索的列的索引或名称。

**退货：**

`pyarrow.ChunkedArray`

按列名称或数字索引选择列。

#### itercolumns[[datasets.table.Table.itercolumns]]

```python
itercolumns(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L407)

**产量：**

`pyarrow.ChunkedArray`按数字顺序遍历所有列的迭代器。

#### 架构[[datasets.table.Table.schema]]

```python
schema()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L416)

**退货：**

`pyarrow.Schema`

表及其列的架构。

#### 列[[数据集.表.表.列]]

```python
columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L426)

**退货：**

`List[pa.ChunkedArray]`

按数字顺序排列的所有列的列表。

#### num_columns[[datasets.table.Table.num_columns]]

```python
num_columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L436)

**退货：**

整数

该表中的列数。

#### num_rows[[datasets.table.Table.num_rows]]

```python
num_rows()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L446)

**退货：**

整数

该表中的行数。

由于表的定义，所有列都有相同的数量
行。

#### 形状[[datasets.table.Table.shape]]

```python
shape()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L459)

**退货：** `(int, int)`

行数和列数。

表的维度：（#rows，#columns）。

#### nbytes[[datasets.table.Table.nbytes]]

```python
nbytes()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L469)

表元素消耗的字节总数。

## InMemoryTable[[datasets.table.InMemoryTable]]

#### datasets.table.InMemoryTable[[datasets.table.InMemoryTable]]

```python
datasets.table.InMemoryTable(table: Table)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L695)

当该表被加载到用户的 RAM 中时，该表被称为内存中的。Pickling 它确实使用内存复制所有数据。
它的实现很简单，直接使用底层的 pyarrow Table 方法。

这与 `MemoryMapped` 表不同，该表的酸洗不会复制所有
内存中的数据。对于 `MemoryMapped`，unpickling 而是从磁盘重新加载表。

当数据适合内存时，必须使用`InMemoryTable`，而`MemoryMapped`保留用于
数据大于内存或当您希望应用程序的内存占用量减少时
保持低调。

#### 验证[[datasets.table.InMemoryTable.validate]]

```python
validate(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L235)

**参数：**

full（`bool`，默认为`False`）：如果`True`，则运行昂贵的检查，否则仅运行便宜的检查。

**加薪：** ``pa.lib.ArrowInvalid``

- ``pa.lib.ArrowInvalid`` -- 如果验证失败

执行验证检查。  如果验证失败，则会引发异常。

默认情况下，仅运行廉价的验证检查。  通票`full=True`
进行彻底的验证检查（可能`O(n)`）。

#### 等于[[datasets.table.InMemoryTable.equals]]

```python
equals(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L251)

**参数：**

other ([Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)) ：要比较的表。

check_metadata `bool`，默认为 `False`) ：是否还应该检查模式元数据相等性。

**返回：** `bool`检查两个表的内容是否相等。

#### to_batches[[datasets.table.InMemoryTable.to_batches]]

```python
to_batches(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L268)

**参数：**

max_chunksize（`int`，默认为`None`）：`RecordBatch`块的最大大小。根据各个列的块布局，各个块可能会更小。

**退货：**

`List[pyarrow.RecordBatch]`

将 Table 转换为（连续）`RecordBatch` 对象的列表。

#### to_pydict[[datasets.table.InMemoryTable.to_pydict]]

```python
to_pydict(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L282)

**返回：** `dict`

将表转换为 `dict` 或 `OrderedDict`。

#### to_pandas[[datasets.table.InMemoryTable.to_pandas]]

```python
to_pandas(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L300)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于分配的箭头内存池。使用默认内存池不通过。

strings_to_categorical（`bool`，默认为`False`）：将字符串（UTF8）和二进制类型编码为`pandas.Categorical`。

类别（`list`，默认为`empty`）：应作为`pandas.Categorical`返回的字段列表。仅适用于类似表的数据结构。

Zero_copy_only（`bool`，默认为`False`）：如果此函数调用需要复制基础数据，则引发`ArrowException`。

integer_object_nulls（`bool`，默认为`False`）：将带有空值的整数转换为对象。date_as_object (`bool`，默认为`True`)：将日期转换为对象。如果`False`，则转换为`datetime64[ns]` dtype。

timestamp_as_object (`bool`，默认为 `False`) ：将非纳秒时间戳 (`np.datetime64`) 转换为对象。如果您的时间戳不适合纳秒时间戳的正常日期范围 (1678 CE-2262 CE)，这非常有用。如果是`False`，则所有时间戳都转换为`datetime64[ns]` dtype。

use_threads (`bool`，默认为`True`) ：是否使用多个线程并行转换。

deduplicate_objects（`bool`，默认为`False`）：创建Python对象时不要创建多个副本，以节省内存使用。转换会比较慢。

ignore_metadata（`bool`，默认为`False`）：如果`True`，请勿使用“pandas”元数据来重建 DataFrame 索引（如果存在）。

安全（`bool`，默认为`True`）：对于某些数据类型，需要进行强制转换才能将数据存储在 pandas DataFrame 或 Series 中（例如，时间戳在 pandas 中始终存储为纳秒）。该选项控制是否安全转换。split_blocks（`bool`，默认为`False`）：如果`True`，则在从`RecordBatch`或`Table`创建pandas.DataFrame时为每一列生成一个内部“块”。虽然这可以暂时减少内存，但请注意，各种 pandas 操作可能会触发“合并”，这可能会导致内存使用量激增。

self_destruct（`bool`，默认为`False`）：实验：如果`True`，则在将 Arrow 对象转换为 pandas 时尝试释放原始 Arrow 内存。如果您在使用此选项调用 `to_pandas` 后使用该对象，它将导致您的程序崩溃。

types_mapper（`function`，默认为`None`）：将 pyarrow DataType 映射到 pandas `ExtensionDtype` 的函数。这可用于覆盖默认的 pandas 类型，以转换内置 pyarrow 类型或在表模式中缺少 `pandas_metadata` 时。该函数接收 pyarrow DataType，并且如果应对该类型使用默认转换，则预计返回 pandas `ExtensionDtype` 或 `None`。如果您有字典映射，则可以将 `dict.get` 作为函数传递。

**返回：** `pandas.Series` 或 `pandas.DataFrame`

`pandas.Series` 或 `pandas.DataFrame` 取决于对象类型

根据需要转换为与 pandas 兼容的 NumPy 数组或 DataFrame。#### to_string[[datasets.table.InMemoryTable.to_string]]

```python
to_string(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L362)

#### 字段[[datasets.table.InMemoryTable.field]]

```python
field(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L381)

**参数：**

i (`Union[int, str]`) ：要检索的字段的索引或名称。

**退货：**

`pyarrow.Field`

按列名称或数字索引选择架构字段。

#### 列[[datasets.table.InMemoryTable.column]]

```python
column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L394)

**参数：**

i (`Union[int, str]`) ：要检索的列的索引或名称。

**退货：**

`pyarrow.ChunkedArray`

按列名称或数字索引选择列。

#### itercolumns[[datasets.table.InMemoryTable.itercolumns]]

```python
itercolumns(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L407)

**产量：**

`pyarrow.ChunkedArray`

按数字顺序遍历所有列的迭代器。

#### 架构[[datasets.table.InMemoryTable.schema]]

```python
schema()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L416)

**退货：**

`pyarrow.Schema`

表及其列的架构。

#### 列[[datasets.table.InMemoryTable.columns]]

```python
columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L426)

**退货：**

`List[pa.ChunkedArray]`

按数字顺序排列的所有列的列表。

#### num_columns[[datasets.table.InMemoryTable.num_columns]]

```python
num_columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L436)

**退货：**

整数

该表中的列数。

#### num_rows[[datasets.table.InMemoryTable.num_rows]]

```python
num_rows()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L446)

**退货：**

整数

该表中的行数。由于表的定义，所有列都有相同的数量
行。

#### 形状[[datasets.table.InMemoryTable.shape]]

```python
shape()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L459)

**退货：** `(int, int)`

行数和列数。

表的维度：（#rows，#columns）。

#### nbytes[[datasets.table.InMemoryTable.nbytes]]

```python
nbytes()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L469)

表元素消耗的字节总数。

#### 列名[[datasets.table.InMemoryTable.column_names]]

```python
column_names()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L476)

表的列的名称。

#### 切片[[datasets.table.InMemoryTable.slice]]

```python
slice(offset = 0, length = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L859)

**参数：**

offset (`int`，默认为 `0`) ：从表开始到切片的偏移量。

length (`int`，默认为`None`)：切片的长度（默认是从偏移量开始直到表末尾）。

**退货：**

`datasets.table.Table`

计算该表的零拷贝切片。

#### 过滤器[[datasets.table.InMemoryTable.filter]]

```python
filter(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L876)

从表中选择记录。完整用法请参见`pyarrow.compute.filter`。

#### 展平[[datasets.table.InMemoryTable.flatten]]

```python
flatten(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L882)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于内存分配，如果需要，否则使用默认池。

**退货：**

`datasets.table.Table`压平这张桌子。  每个具有结构类型的列都被展平
每个结构体字段放入一列。  其他列保持不变。

#### merge_chunks[[datasets.table.InMemoryTable.combine_chunks]]

```python
combine_chunks(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L896)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于内存分配，如果需要，否则使用默认池。

**退货：**

`datasets.table.Table`

通过组合该表的块来创建一个新表。

每列的`ChunkedArray`中的所有底层块都是
连接成零个或一个块。

####cast[[datasets.table.InMemoryTable.cast]]

```python
cast(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L912)

**参数：**

target_schema (`Schema`) ：要转换到的模式，字段的名称和顺序必须匹配。

safe（`bool`，默认为`True`）：检查是否存在溢出或其他不安全的转换。

**退货：**

`datasets.table.Table`

将表值转换为另一个架构。

#### Replace_schema_metadata[[datasets.table.InMemoryTable.replace_schema_metadata]]

```python
replace_schema_metadata(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L927)

**参数：**

元数据（`dict`，默认为`None`）--

**退货：** `datasets.table.Table`

浅拷贝实验：通过替换架构创建表的浅表副本
具有指示的新元数据的键值元数据（可能是`None`，
这会删除任何现有的元数据）。

#### add_column[[datasets.table.InMemoryTable.add_column]]

```python
add_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L941)

**参数：**

i (`int`) ：放置列的索引。

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**返回：** `datasets.table.Table`

添加了传递的列的新表。

将列添加到表中的位置。

返回一个新表，其中添加了列，即原始表
对象保持不变。

####append_column[[datasets.table.InMemoryTable.append_column]]

```python
append_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L962)

**参数：**

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**返回：** `datasets.table.Table`

添加了传递的列的新表。

在列末尾添加列。

#### 删除列[[datasets.table.InMemoryTable.remove_column]]

```python
remove_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L979)

**参数：**

i (`int`) ：要删除的列的索引。

**返回：** `datasets.table.Table`

没有列的新表。

创建新表并删除指定的列。#### set_column[[datasets.table.InMemoryTable.set_column]]

```python
set_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L993)

**参数：**

i (`int`) ：放置列的索引。

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**返回：** `datasets.table.Table`

具有传递的列集的新表。

替换表中的列。

#### rename_columns[[datasets.table.InMemoryTable.rename_columns]]

```python
rename_columns(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1012)

创建新表，并将列重命名为提供的名称。

#### 选择[[datasets.table.InMemoryTable.select]]

```python
select(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1035)

**参数：**

columns (`Union[List[str], List[int]]`) ：要选择的列名称或整数索引。

**退货：** [datasets.table.Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)

具有指定列并保留元数据的新表。

选择表的列。

返回具有指定列并保留元数据的新表。

#### drop[[datasets.table.InMemoryTable.drop]]

```python
drop(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1018)

**参数：**

columns (`List[str]`) ：引用现有列的字段名称列表。

**返回：** `datasets.table.Table`

没有列的新表。

**加薪：** ``KeyError``

- ``KeyError`` -- ：如果传递的任何列名称不存在。

删除一列或多列并返回一个新表。#### from_file[[datasets.table.InMemoryTable.from_file]]

```python
from_file(filename: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L719)

#### from_buffer[[datasets.table.InMemoryTable.from_buffer]]

```python
from_buffer(buffer: Buffer)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L724)

#### from_pandas[[datasets.table.InMemoryTable.from_pandas]]

```python
from_pandas(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L729)

**参数：**

df (`pandas.DataFrame`) --

schema (`pyarrow.Schema`, *可选*) ：箭头表的预期架构。如果我们无法自动推断，这可以用来指示列的类型。如果通过，输出将完全具有此模式。在 DataFrame 列或其索引中找不到的架构中指定的列将引发错误。 DataFrame 中未在架构中指定的其他列或索引级别将被忽略。

keep_index (`bool`, *可选*) ：是否将索引存储为结果`Table`中的附加列。默认值 None 会将索引存储为列，但 RangeIndex 除外，它仅存储为元数据。使用`preserve_index=True`强制将其存储为列。

nthreads（`int`，默认为`None`（最多可使用系统 CPU 计数线程））：如果大于 1，则使用指定的线程数并行将列转换为 Arrow。columns (`List[str]`, *可选*) ：要转换的列的列表。如果`None`，则使用所有列。

safe（`bool`，默认为`True`）：检查溢出或其他不安全的转换，

**返回：** `datasets.table.Table`

将 pandas.DataFrame 转换为箭头表。

生成的箭头表中的列类型是从
DataFrame 中 pandas.Series 的 dtypes。在非对象的情况下
系列中，NumPy dtype 被转换为其 Arrow 等效项。在
`object`的情况，我们需要通过查看来猜测数据类型
本系列中的 Python 对象。

请注意，`object` dtype 的系列没有携带足够的
信息始终导致有意义的箭头类型。在这种情况下
我们无法推断类型，例如因为 DataFrame 的长度为 0 或
该系列仅包含 `None/nan` 对象，类型设置为
空。可以通过构造显式模式来避免此行为
并将其传递给该函数。

示例：
```python
>>> import pandas as pd
>>> import pyarrow as pa
>>> df = pd.DataFrame({
    ...     'int': [1, 2],
    ...     'str': ['a', 'b']
    ... })
>>> pa.Table.from_pandas(df)
<pyarrow.lib.Table object at 0x7f05d1fb1b40>
```

#### from_arrays[[datasets.table.InMemoryTable.from_arrays]]

```python
from_arrays(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L787)

**参数：**

数组 (`List[Union[pyarrow.Array, pyarrow.ChunkedArray]]`) ：应形成表的等长数组。

名称（`List[str]`，*可选*）：表列的名称。如果未通过，则必须通过 schema。schema（`Schema`，默认为`None`）：创建的表的架构。如果未通过，则必须通过名称。

元数据（`Union[dict, Mapping]`，默认为`None`）：模式的可选元数据（如果推断）。

**退货：**

`datasets.table.Table`

从 Arrow 数组构造一个表。

#### from_pydict[[datasets.table.InMemoryTable.from_pydict]]

```python
from_pydict(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L807)

**参数：**

映射 (`Union[dict, Mapping]`) ：字符串到数组或 Python 列表的映射。

schema (`Schema`, 默认为`None`) : 如果不传递，将从 Mapping 值推断

元数据（`Union[dict, Mapping]`，默认为`None`）：模式的可选元数据（如果推断）。

**退货：**

`datasets.table.Table`

从 Arrow 数组或列构造一个表。

#### from_batches[[datasets.table.InMemoryTable.from_batches]]

```python
from_batches(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L843)

**参数：**

batches (`Union[Sequence[pyarrow.RecordBatch], Iterator[pyarrow.RecordBatch]]`) ：要转换的`RecordBatch`的序列，所有模式必须相等。

schema (`Schema`，默认为`None`)：如果不通过，将从第一个`RecordBatch`推断。

**返回：** `datasets.table.Table`

从箭头`RecordBatches`的序列或迭代器构造一个表。

## MemoryMappedTable[[datasets.table.MemoryMappedTable]]

#### datasets.table.MemoryMappedTable[[datasets.table.MemoryMappedTable]]

```python
datasets.table.MemoryMappedTable(table: Table, path: str, replays: typing.Optional[list[tuple[str, tuple, dict]]] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1055)当该表不使用用户的 RAM 但加载数据时，该表被称为内存映射
而是从磁盘。

Pickling 它不会将数据复制到内存中。
相反，只有内存映射箭头文件的路径以及列表被腌制
从磁盘重新加载表时，转换为“重播”。

它的实现需要存储所有已应用转换的历史记录
到底层 pyarrow 表，以便在重新加载表时可以“重播”它们
从磁盘。

这与 `InMemoryTable` 表不同，该表的酸洗确实复制了所有
内存中的数据。

当数据适合内存时，必须使用`InMemoryTable`，而`MemoryMapped`保留用于
数据大于内存或当您希望应用程序的内存占用量减少时
保持低调。

#### 验证[[datasets.table.MemoryMappedTable.validate]]

```python
validate(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L235)

**参数：**

full（`bool`，默认为`False`）：如果`True`，则运行昂贵的检查，否则仅运行便宜的检查。

**加薪：** ``pa.lib.ArrowInvalid``

- ``pa.lib.ArrowInvalid`` -- 如果验证失败

执行验证检查。  如果验证失败，则会引发异常。默认情况下，仅运行廉价的验证检查。  通行证`full=True`
用于彻底的验证检查（可能`O(n)`）。

#### 等于[[datasets.table.MemoryMappedTable.equals]]

```python
equals(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L251)

**参数：**

其他 ([Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)) ：要比较的表。

check_metadata `bool`，默认为 `False`) ：是否还应该检查模式元数据相等性。

**返回：** `bool`

检查两个表的内容是否相等。

#### to_batches[[datasets.table.MemoryMappedTable.to_batches]]

```python
to_batches(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L268)

**参数：**

max_chunksize（`int`，默认为`None`）：`RecordBatch`块的最大大小。根据各个列的块布局，各个块可能会更小。

**退货：**

`List[pyarrow.RecordBatch]`

将 Table 转换为（连续）`RecordBatch` 对象的列表。

#### to_pydict[[datasets.table.MemoryMappedTable.to_pydict]]

```python
to_pydict(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L282)

**返回：** `dict`

将表转换为 `dict` 或 `OrderedDict`。

#### to_pandas[[datasets.table.MemoryMappedTable.to_pandas]]

```python
to_pandas(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L300)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于分配的箭头内存池。使用默认内存池不通过。strings_to_categorical（`bool`，默认为`False`）：将字符串（UTF8）和二进制类型编码为`pandas.Categorical`。

类别（`list`，默认为`empty`）：应作为`pandas.Categorical`返回的字段列表。仅适用于类似表的数据结构。

Zero_copy_only（`bool`，默认为`False`）：如果此函数调用需要复制基础数据，则引发`ArrowException`。

integer_object_nulls（`bool`，默认为`False`）：将带有空值的整数转换为对象。

date_as_object (`bool`，默认为 `True`) ：将日期转换为对象。如果`False`，则转换为`datetime64[ns]` dtype。

timestamp_as_object (`bool`，默认为 `False`) ：将非纳秒时间戳 (`np.datetime64`) 转换为对象。如果您的时间戳不适合纳秒时间戳的正常日期范围 (1678 CE-2262 CE)，这非常有用。如果`False`，则所有时间戳都转换为`datetime64[ns]` dtype。

use_threads (`bool`，默认为`True`) ：是否使用多个线程并行转换。

deduplicate_objects（`bool`​​，默认为`False`）：创建Python对象时不要创建多个副本，以节省内存使用。转换会比较慢。ignore_metadata（`bool`，默认为`False`）：如果`True`，请勿使用“pandas”元数据来重建 DataFrame 索引（如果存在）。

安全（`bool`，默认为`True`）：对于某些数据类型，需要进行强制转换才能将数据存储在 pandas DataFrame 或 Series 中（例如，时间戳在 pandas 中始终存储为纳秒）。该选项控制是否安全转换。

split_blocks（`bool`，默认为`False`）：如果`True`，则在从`RecordBatch`或`Table`创建pandas.DataFrame时为每一列生成一个内部“块”。虽然这可以暂时减少内存，但请注意，各种 pandas 操作可能会触发“合并”，这可能会导致内存使用量激增。

self_destruct（`bool`，默认为`False`）：实验：如果`True`，则在将 Arrow 对象转换为 pandas 时尝试释放原始 Arrow 内存。如果您在使用此选项调用 `to_pandas` 后使用该对象，它将导致您的程序崩溃。types_mapper（`function`，默认为`None`）：将 pyarrow DataType 映射到 pandas `ExtensionDtype` 的函数。这可用于覆盖默认的 pandas 类型，以转换内置 pyarrow 类型或在表模式中缺少 `pandas_metadata` 时。该函数接收 pyarrow DataType，并且如果应为该类型使用默认转换，则预计返回 pandas `ExtensionDtype` 或 `None`。如果您有字典映射，则可以将 `dict.get` 作为函数传递。

**返回：** `pandas.Series` 或 `pandas.DataFrame`

`pandas.Series` 或 `pandas.DataFrame` 取决于对象类型

根据需要转换为与 pandas 兼容的 NumPy 数组或 DataFrame。

#### to_string[[datasets.table.MemoryMappedTable.to_string]]

```python
to_string(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L362)

#### 字段[[datasets.table.MemoryMappedTable.field]]

```python
field(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L381)

**参数：**

i (`Union[int, str]`) ：要检索的字段的索引或名称。

**退货：**

`pyarrow.Field`

按列名称或数字索引选择架构字段。

#### 列[[datasets.table.MemoryMappedTable.column]]

```python
column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L394)

**参数：**

i (`Union[int, str]`) ：要检索的列的索引或名称。

**退货：**

`pyarrow.ChunkedArray`

按列名称或数字索引选择列。#### itercolumns[[datasets.table.MemoryMappedTable.itercolumns]]

```python
itercolumns(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L407)

**产量：**

`pyarrow.ChunkedArray`

按数字顺序遍历所有列的迭代器。

#### 架构[[datasets.table.MemoryMappedTable.schema]]

```python
schema()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L416)

**退货：**

`pyarrow.Schema`

表及其列的架构。

#### 列[[datasets.table.MemoryMappedTable.columns]]

```python
columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L426)

**退货：**

`List[pa.ChunkedArray]`

按数字顺序排列的所有列的列表。

#### num_columns[[datasets.table.MemoryMappedTable.num_columns]]

```python
num_columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L436)

**退货：**

整数

该表中的列数。

#### num_rows[[datasets.table.MemoryMappedTable.num_rows]]

```python
num_rows()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L446)

**退货：**

整数

该表中的行数。

由于表的定义，所有列都有相同的数量
行。

#### 形状[[datasets.table.MemoryMappedTable.shape]]

```python
shape()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L459)

**返回：** `(int, int)`

行数和列数。

表的维度：（#rows，#columns）。

#### nbytes[[datasets.table.MemoryMappedTable.nbytes]]

```python
nbytes()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L469)

表元素消耗的字节总数。

#### 列名[[datasets.table.MemoryMappedTable.column_names]]

```python
column_names()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L476)

表的列的名称。#### 切片[[datasets.table.MemoryMappedTable.slice]]

```python
slice(offset = 0, length = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1114)

**参数：**

offset (`int`，默认为 `0`) ：从表开始到切片的偏移量。

length (`int`，默认为`None`)：切片的长度（默认是从偏移量开始直到表末尾）。

**退货：**

`datasets.table.Table`

计算该表的零拷贝切片。

#### 过滤器[[datasets.table.MemoryMappedTable.filter]]

```python
filter(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1133)

从表中选择记录。完整使用请参见`pyarrow.compute.filter`。

#### 展平[[datasets.table.MemoryMappedTable.flatten]]

```python
flatten(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1141)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于内存分配，如果需要，否则使用默认池。

**退货：**

`datasets.table.Table`

压平这张桌子。  每个具有结构类型的列都被展平
每个结构体字段放入一列。  其他列保持不变。

#### merge_chunks[[datasets.table.MemoryMappedTable.combine_chunks]]

```python
combine_chunks(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1157)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于内存分配，如果需要，否则使用默认池。

**退货：**

`datasets.table.Table`

通过组合该表的块来创建一个新表。每列的 ChunkedArray 中的所有底层块都是
连接成零个或一个块。

####cast[[datasets.table.MemoryMappedTable.cast]]

```python
cast(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1175)

**参数：**

target_schema (`Schema`) ：要转换到的模式，字段的名称和顺序必须匹配。

safe（`bool`，默认为`True`）：检查溢出或其他不安全的转换。

**退货：**

`datasets.table.Table`

将表值转换为另一个模式

#### Replace_schema_metadata[[datasets.table.MemoryMappedTable.replace_schema_metadata]]

```python
replace_schema_metadata(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1192)

**参数：**

元数据（`dict`，默认为`None`）--

**返回：** `datasets.table.Table`

浅拷贝

实验：通过替换架构创建表的浅表副本
具有指示的新元数据的键值元数据（可能是 None，
这会删除任何现有的元数据。

#### add_column[[datasets.table.MemoryMappedTable.add_column]]

```python
add_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1208)

**参数：**

i (`int`) ：放置列的索引。

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**退货：** `datasets.table.Table`

添加了传递的列的新表。

将列添加到表中的位置。返回一个新表，其中添加了列，即原始表
对象保持不变。

####append_column[[datasets.table.MemoryMappedTable.append_column]]

```python
append_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1231)

**参数：**

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**退货：** `datasets.table.Table`

添加了传递的列的新表。

在列末尾添加列。

#### 删除列[[datasets.table.MemoryMappedTable.remove_column]]

```python
remove_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1250)

**参数：**

i (`int`) ：要删除的列的索引。

**返回：** `datasets.table.Table`

没有列的新表。

创建新表并删除指定的列。

#### set_column[[datasets.table.MemoryMappedTable.set_column]]

```python
set_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1266)

**参数：**

i (`int`) ：放置列的索引。

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**返回：** `datasets.table.Table`

具有传递的列集的新表。

替换表中的列。

#### rename_columns[[datasets.table.MemoryMappedTable.rename_columns]]

```python
rename_columns(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1287)

创建新表，并将列重命名为提供的名称。#### 选择[[datasets.table.MemoryMappedTable.select]]

```python
select(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1314)

**参数：**

columns (`Union[List[str], List[int]]`) ：要选择的列名称或整数索引。

**退货：** [datasets.table.Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)

具有指定列并保留元数据的新表。

选择表的列。

返回具有指定列并保留元数据的新表。

#### drop[[datasets.table.MemoryMappedTable.drop]]

```python
drop(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1295)

**参数：**

columns (`List[str]`) ：引用现有列的字段名称列表。

**退货：** `datasets.table.Table`

没有列的新表。

**加薪：** ``KeyError``

- ``KeyError`` -- ：如果传递的任何列名称不存在。

删除一列或多列并返回一个新表。

#### from_file[[datasets.table.MemoryMappedTable.from_file]]

```python
from_file(filename: str, replays = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1081)

## ConcatenationTable[[datasets.table.ConcatenationTable]]

#### datasets.table.ConcatenationTable[[datasets.table.ConcatenationTable]]

```python
datasets.table.ConcatenationTable(table: Table, blocks: list)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1339)

该表来自多个称为块的表的串联。
它可以在轴 0（追加行）和轴 1（追加列）上进行串联。底层表称为“块”，可以是 `InMemoryTable`
或 `MemoryMappedTable` 对象。
这允许组合来自内存或内存映射的表。
当 `ConcatenationTable` 被 pickle 时，每个块都会被 pickle：
- 通过复制内存中的所有数据来腌制`InMemoryTable`对象。
- MemoryMappedTable 对象被腌制，而不将数据复制到内存中。
相反，只有内存映射箭头文件的路径以及列表被腌制
从磁盘重新加载表时，转换为“重播”。

它的实现需要单独存储每个块。
`blocks` 属性存储块列表的列表。
第一个轴沿轴 0 连接表格（它附加行），
而第二个轴则沿轴 1 连接表格（它附加列）。

如果在轴 0 上连接时缺少某些列，则会用空值填充它们。
这是使用 `pyarrow.concat_tables(tables, promote=True)` 完成的。

您可以通过访问 `ConcatenationTable.table` 属性来访问完全组合的表，
并通过访问 `ConcatenationTable.blocks` 属性来阻止。

#### 验证[[datasets.table.ConcatenationTable.validate]]

```python
validate(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L235)

**参数：**full（`bool`，默认为`False`）：如果`True`，则运行昂贵的检查，否则仅运行便宜的检查。

**加薪：** ``pa.lib.ArrowInvalid``

- ``pa.lib.ArrowInvalid`` -- 如果验证失败

执行验证检查。  如果验证失败，则会引发异常。

默认情况下，仅运行廉价的验证检查。  通票`full=True`
进行彻底的验证检查（可能`O(n)`）。

#### 等于[[datasets.table.ConcatenationTable.equals]]

```python
equals(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L251)

**参数：**

其他 ([Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)) ：要比较的表。

check_metadata `bool`，默认为 `False`) ：是否也应该检查模式元数据相等性。

**退货：** `bool`

检查两个表的内容是否相等。

#### to_batches[[datasets.table.ConcatenationTable.to_batches]]

```python
to_batches(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L268)

**参数：**

max_chunksize（`int`，默认为`None`）：`RecordBatch`块的最大大小。根据各个列的块布局，各个块可能会更小。

**退货：**

`List[pyarrow.RecordBatch]`

将 Table 转换为（连续）`RecordBatch` 对象的列表。

#### to_pydict[[datasets.table.ConcatenationTable.to_pydict]]

```python
to_pydict(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L282)

**退货：** `dict`

将表转换为 `dict` 或 `OrderedDict`。

#### to_pandas[[datasets.table.ConcatenationTable.to_pandas]]

```python
to_pandas(*args, **kwargs)
```[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L300)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于分配的箭头内存池。使用默认内存池不通过。

strings_to_categorical（`bool`，默认为`False`）：将字符串（UTF8）和二进制类型编码为`pandas.Categorical`。

类别（`list`，默认为`empty`）：应作为`pandas.Categorical`返回的字段列表。仅适用于类似表的数据结构。

Zero_copy_only（`bool`，默认为`False`）：如果此函数调用需要复制基础数据，则引发`ArrowException`。

integer_object_nulls（`bool`，默认为`False`）：将带有空值的整数转换为对象。

date_as_object (`bool`, 默认为`True`) : 将日期转换为对象。如果`False`，则转换为`datetime64[ns]` dtype。

timestamp_as_object (`bool`，默认为 `False`) ：将非纳秒时间戳 (`np.datetime64`) 转换为对象。如果您的时间戳不适合纳秒时间戳的正常日期范围 (1678 CE-2262 CE)，这非常有用。如果`False`，则所有时间戳都转换为`datetime64[ns]` dtype。

use_threads (`bool`，默认为`True`) ：是否使用多个线程并行转换。deduplicate_objects（`bool`，默认为`False`）：创建Python对象时不要创建多个副本，以节省内存使用。转换会比较慢。

ignore_metadata（`bool`，默认为`False`）：如果`True`，请勿使用“pandas”元数据来重建 DataFrame 索引（如果存在）。

安全（`bool`，默认为`True`）：对于某些数据类型，需要进行强制转换才能将数据存储在 pandas DataFrame 或 Series 中（例如，时间戳在 pandas 中始终存储为纳秒）。该选项控制是否安全转换。

split_blocks（`bool`，默认为`False`）：如果`True`，则在从`RecordBatch`或`Table`创建pandas.DataFrame时为每一列生成一个内部“块”。虽然这可以暂时减少内存，但请注意，各种 pandas 操作可能会触发“合并”，这可能会导致内存使用量激增。

self_destruct（`bool`，默认为`False`）：实验：如果`True`，则在将 Arrow 对象转换为 pandas 时尝试释放原始 Arrow 内存。如果您在使用此选项调用 `to_pandas` 后使用该对象，它将导致您的程序崩溃。types_mapper（`function`，默认为`None`）：将 pyarrow DataType 映射到 pandas `ExtensionDtype` 的函数。这可用于覆盖默认的 pandas 类型，以转换内置 pyarrow 类型或在表模式中缺少 `pandas_metadata` 时。该函数接收 pyarrow DataType，并且如果应对该类型使用默认转换，则预计返回 pandas `ExtensionDtype` 或 `None`。如果您有字典映射，则可以将 `dict.get` 作为函数传递。

**返回：** `pandas.Series` 或 `pandas.DataFrame`

`pandas.Series` 或 `pandas.DataFrame` 取决于对象类型

根据需要转换为与 pandas 兼容的 NumPy 数组或 DataFrame。

#### to_string[[datasets.table.ConcatenationTable.to_string]]

```python
to_string(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L362)

#### 字段[[datasets.table.ConcatenationTable.field]]

```python
field(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L381)

**参数：**

i (`Union[int, str]`) ：要检索的字段的索引或名称。

**退货：**

`pyarrow.Field`

按列名称或数字索引选择架构字段。

#### 列[[datasets.table.ConcatenationTable.column]]

```python
column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L394)

**参数：**

i (`Union[int, str]`) ：要检索的列的索引或名称。

**退货：**

`pyarrow.ChunkedArray`

按列名称或数字索引选择列。#### itercolumns[[datasets.table.ConcatenationTable.itercolumns]]

```python
itercolumns(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L407)

**产量：**

`pyarrow.ChunkedArray`

按数字顺序遍历所有列的迭代器。

#### 架构[[datasets.table.ConcatenationTable.schema]]

```python
schema()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L416)

**退货：**

`pyarrow.Schema`

表及其列的架构。

#### 列[[datasets.table.ConcatenationTable.columns]]

```python
columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L426)

**退货：**

`List[pa.ChunkedArray]`

按数字顺序排列的所有列的列表。

#### num_columns[[datasets.table.ConcatenationTable.num_columns]]

```python
num_columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L436)

**退货：**

整数

该表中的列数。

#### num_rows[[datasets.table.ConcatenationTable.num_rows]]

```python
num_rows()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L446)

**退货：**

整数

该表中的行数。

由于表的定义，所有列都有相同的数量
行。

#### 形状[[datasets.table.ConcatenationTable.shape]]

```python
shape()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L459)

**返回：** `(int, int)`

行数和列数。

表的维度：（#rows，#columns）。

#### nbytes[[datasets.table.ConcatenationTable.nbytes]]

```python
nbytes()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L469)

表元素消耗的字节总数。

#### 列名[[datasets.table.ConcatenationTable.column_names]]

```python
column_names()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L476)

表的列的名称。#### 切片[[datasets.table.ConcatenationTable.slice]]

```python
slice(offset = 0, length = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1548)

**参数：**

offset (`int`，默认为 `0`) ：从表开始到切片的偏移量。

length (`int`，默认为`None`)：切片的长度（默认是从偏移量开始直到表末尾）。

**退货：**

`datasets.table.Table`

计算该表的零拷贝切片。

#### 过滤器[[datasets.table.ConcatenationTable.filter]]

```python
filter(mask, *args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1579)

从表中选择记录。完整用法请参见`pyarrow.compute.filter`。

#### 展平[[datasets.table.ConcatenationTable.flatten]]

```python
flatten(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1590)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于内存分配，如果需要，否则使用默认池。

**退货：**

`datasets.table.Table`

压平这张桌子。  每个具有结构类型的列都被展平
每个结构体字段放入一列。  其他列保持不变。

#### merge_chunks[[datasets.table.ConcatenationTable.combine_chunks]]

```python
combine_chunks(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1608)

**参数：**

memory_pool（`MemoryPool`，默认为`None`）：用于内存分配，如果需要，否则使用默认池。

**退货：**

`datasets.table.Table`

通过组合该表的块来创建一个新表。每列的`ChunkedArray`中的所有底层块都是
连接成零个或一个块。

####cast[[datasets.table.ConcatenationTable.cast]]

```python
cast(target_schema, *args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1628)

**参数：**

target_schema (`Schema`) ：要转换到的模式，字段的名称和顺序必须匹配。

safe（`bool`，默认为`True`）：检查溢出或其他不安全的转换。

**退货：**

`datasets.table.Table`

将表值转换为另一个架构。

#### Replace_schema_metadata[[datasets.table.ConcatenationTable.replace_schema_metadata]]

```python
replace_schema_metadata(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1659)

**参数：**

元数据（`dict`，默认为`None`）--

**返回：** `datasets.table.Table`

浅拷贝

实验：通过替换架构创建表的浅表副本
具有指示的新元数据的键值元数据（可能是`None`，
这会删除任何现有的元数据）。

#### add_column[[datasets.table.ConcatenationTable.add_column]]

```python
add_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1677)

**参数：**

i (`int`) ：放置列的索引。

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**退货：** `datasets.table.Table`

添加了传递的列的新表。

将列添加到表中的位置。返回一个新表，其中添加了列，即原始表
对象保持不变。

####append_column[[datasets.table.ConcatenationTable.append_column]]

```python
append_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1698)

**参数：**

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**返回：** `datasets.table.Table`

添加了传递的列的新表。

在列末尾添加列。

#### 删除列[[datasets.table.ConcatenationTable.remove_column]]

```python
remove_column(i, *args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1715)

**参数：**

i (`int`) ：要删除的列的索引。

**返回：** `datasets.table.Table`

没有列的新表。

创建新表并删除指定的列。

#### set_column[[datasets.table.ConcatenationTable.set_column]]

```python
set_column(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1739)

**参数：**

i (`int`) ：放置列的索引。

field_ (`Union[str, pyarrow.Field]`) ：如果传递字符串，则从列数据推导出类型。

列 (`Union[pyarrow.Array, List[pyarrow.Array]]`) ：列数据。

**退货：** `datasets.table.Table`

具有传递的列集的新表。

替换表中的列。

#### rename_columns[[datasets.table.ConcatenationTable.rename_columns]]

```python
rename_columns(names, *args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1758)

创建新表，并将列重命名为提供的名称。#### 选择[[datasets.table.ConcatenationTable.select]]

```python
select(columns, *args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1792)

**参数：**

columns (`Union[List[str], List[int]]`) ：要选择的列名称或整数索引。

**退货：** [datasets.table.Table](/docs/datasets/v5.2.0/en/package_reference/table_classes#datasets.table.Table)

具有指定列并保留元数据的新表。

选择表的列。

返回具有指定列并保留元数据的新表。

#### drop[[datasets.table.ConcatenationTable.drop]]

```python
drop(columns, *args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1771)

**参数：**

columns (`List[str]`) ：引用现有列的字段名称列表。

**返回：** `datasets.table.Table`

没有列的新表。

**加薪：** ``KeyError``

- ``KeyError`` -- ：如果传递的任何列名称不存在。

删除一列或多列并返回一个新表。

#### from_blocks[[datasets.table.ConcatenationTable.from_blocks]]

```python
from_blocks(blocks: ~TableBlockContainer)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1444)

#### from_tables[[datasets.table.ConcatenationTable.from_tables]]

```python
from_tables(tables: list, axis: int = 0)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1458)

**参数：**

表格（`Table`列表或`pyarrow.Table`列表）：表格列表。

axis (`{0, 1}`，默认为 `0`，表示在行上)：要连接的轴，其中 `0` 表示在行上（垂直），`1` 表示在列上（水平）。  

从表列表创建`ConcatenationTable`。

## 实用程序[[datasets.table.concat_tables]]#### datasets.table.concat_tables[[datasets.table.concat_tables]]

```python
datasets.table.concat_tables(tables: list, axis: int = 0)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1812)

**参数：**

表（`Table`列表）：要连接的表列表。

axis (`{0, 1}`，默认为`0`，表示在行上)：要连接的轴，其中`0`表示在行上（垂直），`1`表示在列上（水平）。  

**退货：** `datasets.table.Table`

如果输入表的数量 > 1，则返回的表是`datasets.table.ConcatenationTable`。
否则，如果只有一张表，则按原样返回。

连接表。

#### datasets.table.list_table_cache_files[[datasets.table.list_table_cache_files]]

```python
datasets.table.list_table_cache_files(table: Table)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/table.py#L1835)

**退货：** `List[str]`

表加载的缓存文件的路径列表。

获取表加载的缓存文件。
当表的部分内容通过内存映射来自磁盘时，将使用缓存文件。

### 主要课程
https://huggingface.co/docs/datasets/v5.2.0/package_reference/main_classes.md