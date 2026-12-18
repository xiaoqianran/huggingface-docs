# Tensorflow API[[safetensors.tensorflow.load_file]]

#### safetensors.tensorflow.load_file[[safetensors.tensorflow.load_file]]

```python
safetensors.tensorflow.load_file(filename: typing.Union[str, os.PathLike], backend: str = 'mmap')
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/tensorflow.py#L112)

**Parameters:**

filename (`str`, or `os.PathLike`)) : The name of the file which contains the tensors

backend (`str`, *optional*, defaults to `"mmap"`) : Storage backend used to serve tensor bytes. `"mmap"` (default) and `"pread"` uses `pread(2)` to read tensor bytes.

**Returns:** `Dict[str, tf.Tensor]`

dictionary that contains name as key, value as `tf.Tensor`

Loads a safetensors file into tensorflow format.

Example:

```python
from safetensors.tensorflow import load_file

file_path = "./my_folder/bert.safetensors"
loaded = load_file(file_path)
```

#### safetensors.tensorflow.load[[safetensors.tensorflow.load]]

```python
safetensors.tensorflow.load(data: bytes)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/tensorflow.py#L85)

**Parameters:**

data (`bytes`) : The content of a safetensors file

**Returns:** `Dict[str, tf.Tensor]`

dictionary that contains name as key, value as `tf.Tensor` on cpu

Loads a safetensors file into tensorflow format from pure bytes.

Example:

```python
from safetensors.tensorflow import load

file_path = "./my_folder/bert.safetensors"
with open(file_path, "rb") as f:
    data = f.read()

loaded = load(data)
```

#### safetensors.tensorflow.save_file[[safetensors.tensorflow.save_file]]

```python
safetensors.tensorflow.save_file(tensors: typing.Dict[str, tensorflow.Tensor], filename: typing.Union[str, os.PathLike], metadata: typing.Optional[typing.Dict[str, str]] = None, direct: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/tensorflow.py#L41)

**Parameters:**

tensors (`Dict[str, tf.Tensor]`) : The incoming tensors. Tensors need to be contiguous and dense.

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
from safetensors.tensorflow import save_file
import tensorflow as tf

tensors = {"embedding": tf.zeros((512, 1024)), "attention": tf.zeros((256, 256))}
save_file(tensors, "model.safetensors")
```

#### safetensors.tensorflow.save[[safetensors.tensorflow.save]]

```python
safetensors.tensorflow.save(tensors: typing.Dict[str, tensorflow.Tensor], metadata: typing.Optional[typing.Dict[str, str]] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/tensorflow.py#L10)

**Parameters:**

tensors (`Dict[str, tf.Tensor]`) : The incoming tensors. Tensors need to be contiguous and dense.

metadata (`Dict[str, str]`, *optional*, defaults to `None`) : Optional text only metadata you might want to save in your header. For instance it can be useful to specify more about the underlying tensors. This is purely informative and does not affect tensor loading.

**Returns:** `bytes`

The raw bytes representing the format

Saves a dictionary of tensors into raw bytes in safetensors format.

Example:

```python
from safetensors.tensorflow import save
import tensorflow as tf

tensors = {"embedding": tf.zeros((512, 1024)), "attention": tf.zeros((256, 256))}
byte_data = save(tensors)
```

### PaddlePaddle API[[safetensors.paddle.load_file]]
https://huggingface.co/docs/safetensors/main/api/paddle.md
