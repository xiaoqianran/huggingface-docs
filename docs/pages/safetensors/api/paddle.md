# PaddlePaddle API[[safetensors.paddle.load_file]]

#### safetensors.paddle.load_file[[safetensors.paddle.load_file]]

```python
safetensors.paddle.load_file(filename: typing.Union[str, os.PathLike], device = 'cpu', backend: str = 'mmap')
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/paddle.py#L132)

**Parameters:**

filename (`str`, or `os.PathLike`)) : The name of the file which contains the tensors

device (`Union[Dict[str, any], str]`, *optional*, defaults to `cpu`) : The device where the tensors need to be located after load. available options are all regular paddle device locations

backend (`str`, *optional*, defaults to `"mmap"`) : Storage backend used to serve tensor bytes. `"mmap"` (default) and `"pread"` uses `pread(2)` to read tensor bytes.

**Returns:** `Dict[str, paddle.Tensor]`

dictionary that contains name as key, value as `paddle.Tensor`

Loads a safetensors file into paddle format.

Example:

```python
from safetensors.paddle import load_file

file_path = "./my_folder/bert.safetensors"
loaded = load_file(file_path)
```

#### safetensors.paddle.load[[safetensors.paddle.load]]

```python
safetensors.paddle.load(data: bytes, device: str = 'cpu')
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/paddle.py#L101)

**Parameters:**

data (`bytes`) : The content of a safetensors file

**Returns:** `Dict[str, paddle.Tensor]`

dictionary that contains name as key, value as `paddle.Tensor` on cpu

Loads a safetensors file into paddle format from pure bytes.

Example:

```python
from safetensors.paddle import load

file_path = "./my_folder/bert.safetensors"
with open(file_path, "rb") as f:
    data = f.read()

loaded = load(data)
```

#### safetensors.paddle.save_file[[safetensors.paddle.save_file]]

```python
safetensors.paddle.save_file(tensors: typing.Dict[str, paddle.Tensor], filename: typing.Union[str, os.PathLike], metadata: typing.Optional[typing.Dict[str, str]] = None, direct: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/paddle.py#L52)

**Parameters:**

tensors (`Dict[str, paddle.Tensor]`) : The incoming tensors. Tensors need to be contiguous and dense.

filename (`str`, or `os.PathLike`)) : The filename we're saving into.

metadata (`Dict[str, str]`, *optional*, defaults to `None`) : Optional text only metadata you might want to save in your header. For instance it can be useful to specify more about the underlying tensors. This is purely informative and does not affect tensor loading.

direct (`bool`, *optional*) : Whether to write the file directly to the disk, bypassing the page cache. `None`, the default, does so for a file larger than 16 MiB; `True` for any file; `False` for none. Filesystems that do not support direct writes always go through the cache. Linux only.

**Returns:** `FileLayout`

where the file holds each tensor: `data_offset`, the start of
the data section, and `tensors`, each tensor's dtype, shape and offsets
within that section, by name, in file order.

Saves a dictionary of tensors into raw bytes in safetensors format.

Example:

```python
from safetensors.paddle import save_file
import paddle

tensors = {"embedding": paddle.zeros((512, 1024)), "attention": paddle.zeros((256, 256))}
save_file(tensors, "model.safetensors")
```

#### safetensors.paddle.save[[safetensors.paddle.save]]

```python
safetensors.paddle.save(tensors: typing.Dict[str, paddle.Tensor], metadata: typing.Optional[typing.Dict[str, str]] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/paddle.py#L19)

**Parameters:**

tensors (`Dict[str, paddle.Tensor]`) : The incoming tensors. Tensors need to be contiguous and dense.

metadata (`Dict[str, str]`, *optional*, defaults to `None`) : Optional text only metadata you might want to save in your header. For instance it can be useful to specify more about the underlying tensors. This is purely informative and does not affect tensor loading.

**Returns:** `bytes`

The raw bytes representing the format

Saves a dictionary of tensors into raw bytes in safetensors format.

Example:

```python
from safetensors.paddle import save
import paddle

tensors = {"embedding": paddle.zeros((512, 1024)), "attention": paddle.zeros((256, 256))}
byte_data = save(tensors)
```

### Flax API[[safetensors.flax.load_file]]
https://huggingface.co/docs/safetensors/main/api/flax.md
