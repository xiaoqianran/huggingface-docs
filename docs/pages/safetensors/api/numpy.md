# Numpy API[[safetensors.numpy.load_file]]

#### safetensors.numpy.load_file[[safetensors.numpy.load_file]]

```python
safetensors.numpy.load_file(filename: typing.Union[str, os.PathLike], backend: str = 'mmap')
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/numpy.py#L134)

**Parameters:**

filename (`str`, or `os.PathLike`)) : The name of the file which contains the tensors

backend (`str`, *optional*, defaults to `"mmap"`) : Storage backend used to serve tensor bytes. `"mmap"` (default) and `"pread"` uses `pread(2)` to read tensor bytes. On Linux and macOS, a file larger than 2 MiB is read in parallel with either; on Linux, what the page cache does not hold of it is read from the disk directly and stays out of the cache.

**Returns:** `Dict[str, np.ndarray]`

dictionary that contains name as key, value as `np.ndarray`

Loads a safetensors file into numpy format.

Example:

```python
from safetensors.numpy import load_file

file_path = "./my_folder/bert.safetensors"
loaded = load_file(file_path)
```

#### safetensors.numpy.load[[safetensors.numpy.load]]

```python
safetensors.numpy.load(data: bytes)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/numpy.py#L107)

**Parameters:**

data (`bytes`) : The content of a safetensors file

**Returns:** `Dict[str, np.ndarray]`

dictionary that contains name as key, value as `np.ndarray` on cpu

Loads a safetensors file into numpy format from pure bytes.

Example:

```python
from safetensors.numpy import load

file_path = "./my_folder/bert.safetensors"
with open(file_path, "rb") as f:
    data = f.read()

loaded = load(data)
```

#### safetensors.numpy.save_file[[safetensors.numpy.save_file]]

```python
safetensors.numpy.save_file(tensor_dict: typing.Dict[str, numpy.ndarray], filename: typing.Union[str, os.PathLike], metadata: typing.Optional[typing.Dict[str, str]] = None, direct: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/numpy.py#L62)

**Parameters:**

tensor_dict (`Dict[str, np.ndarray]`) : The incoming tensors. Tensors need to be contiguous and dense.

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
from safetensors.numpy import save_file
import numpy as np

tensors = {"embedding": np.zeros((512, 1024)), "attention": np.zeros((256, 256))}
save_file(tensors, "model.safetensors")
```

#### safetensors.numpy.save[[safetensors.numpy.save]]

```python
safetensors.numpy.save(tensor_dict: typing.Dict[str, numpy.ndarray], metadata: typing.Optional[typing.Dict[str, str]] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/numpy.py#L30)

**Parameters:**

tensor_dict (`Dict[str, np.ndarray]`) : The incoming tensors. Tensors need to be contiguous and dense.

metadata (`Dict[str, str]`, *optional*, defaults to `None`) : Optional text only metadata you might want to save in your header. For instance it can be useful to specify more about the underlying tensors. This is purely informative and does not affect tensor loading.

**Returns:** `bytes`

The raw bytes representing the format

Saves a dictionary of tensors into raw bytes in safetensors format.

Example:

```python
from safetensors.numpy import save
import numpy as np

tensors = {"embedding": np.zeros((512, 1024)), "attention": np.zeros((256, 256))}
byte_data = save(tensors)
```

### Torch API[[safetensors.torch.load_file]]
https://huggingface.co/docs/safetensors/main/api/torch.md
