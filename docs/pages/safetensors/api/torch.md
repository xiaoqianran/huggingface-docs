# Torch API[[safetensors.torch.load_file]]

#### safetensors.torch.load_file[[safetensors.torch.load_file]]

```python
safetensors.torch.load_file(filename: typing.Union[str, os.PathLike], device: typing.Union[str, int] = 'cpu', backend: str = 'mmap')
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py#L345)

**Parameters:**

filename (`str`, or `os.PathLike`) : The name of the file which contains the tensors

device (`Union[str, int]`, *optional*, defaults to `cpu`) : The device where the tensors need to be located after load. available options are all regular torch device locations.

backend (`str`, *optional*, defaults to `"mmap"`) : Storage backend used to serve tensor bytes. `"mmap"` (default) and `"pread"` uses `pread(2)` to read tensor bytes. On Linux and macOS, `"pread"` on the CPU reads a file larger than 2 MiB in parallel.

**Returns:** `Dict[str, torch.Tensor]`

dictionary that contains name as key, value as `torch.Tensor`

Loads a safetensors file into torch format.

Example:

```python
from safetensors.torch import load_file

file_path = "./my_folder/bert.safetensors"
loaded = load_file(file_path)
```

#### safetensors.torch.load[[safetensors.torch.load]]

```python
safetensors.torch.load(data: bytes)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py#L382)

**Parameters:**

data (`bytes`) : The content of a safetensors file

**Returns:** `Dict[str, torch.Tensor]`

dictionary that contains name as key, value as `torch.Tensor` on cpu

Loads a safetensors file into torch format from pure bytes.
For packed FP4 tensors, the last dimension counts pairs of FP4 values.

Example:

```python
from safetensors.torch import load

file_path = "./my_folder/bert.safetensors"
with open(file_path, "rb") as f:
    data = f.read()

loaded = load(data)
```

#### safetensors.torch.save_file[[safetensors.torch.save_file]]

```python
safetensors.torch.save_file(tensors: typing.Dict[str, torch.Tensor], filename: typing.Union[str, os.PathLike], metadata: typing.Optional[typing.Dict[str, str]] = None, direct: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py#L294)

**Parameters:**

tensors (`Dict[str, torch.Tensor]`) : The incoming tensors. Tensors need to be contiguous and dense.

filename (`str`, or `os.PathLike`)) : The filename we're saving into.

metadata (`Dict[str, str]`, *optional*, defaults to `None`) : Optional text only metadata you might want to save in your header. For instance it can be useful to specify more about the underlying tensors. This is purely informative and does not affect tensor loading.

direct (`bool`, *optional*) : Whether to write the file directly to the disk, bypassing the page cache. `None`, the default, does so for a file larger than 16 MiB; `True` for any file; `False` for none. Filesystems that do not support direct writes always go through the cache. Linux only.

**Returns:** `FileLayout`

where the file holds each tensor: `data_offset`, the start of
the data section, and `tensors`, each tensor's dtype, shape and offsets
within that section, by name, in file order.

Saves a dictionary of tensors into `filename` in safetensors format.
There is no mechanism in place to prevent the caller from modifying the data while a file save occurs,
please be wary when calling `save_file` and modifying tensors referenced in the `tensors` dict concurrently;
it may lead to corrupted files.

Example:

```python
from safetensors.torch import save_file
import torch

tensors = {"embedding": torch.zeros((512, 1024)), "attention": torch.zeros((256, 256))}
save_file(tensors, "model.safetensors")
```

#### safetensors.torch.save[[safetensors.torch.save]]

```python
safetensors.torch.save(tensors: typing.Dict[str, torch.Tensor], metadata: typing.Optional[typing.Dict[str, str]] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py#L262)

**Parameters:**

tensors (`Dict[str, torch.Tensor]`) : The incoming tensors. Tensors need to be contiguous and dense.

metadata (`Dict[str, str]`, *optional*, defaults to `None`) : Optional text only metadata you might want to save in your header. For instance it can be useful to specify more about the underlying tensors. This is purely informative and does not affect tensor loading.

**Returns:** `bytes`

The raw bytes representing the format

Saves a dictionary of tensors into raw bytes in safetensors format.

Example:

```python
from safetensors.torch import save
import torch

tensors = {"embedding": torch.zeros((512, 1024)), "attention": torch.zeros((256, 256))}
byte_data = save(tensors)
```

#### safetensors.torch.load_model[[safetensors.torch.load_model]]

```python
safetensors.torch.load_model(model: Module, filename: typing.Union[str, os.PathLike], strict: bool = True, device: typing.Union[str, int] = 'cpu', backend: str = 'mmap')
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py#L203)

**Parameters:**

model (`torch.nn.Module`) : The model to load onto.

filename (`str`, or `os.PathLike`) : The filename location to load the file from.

strict (`bool`, *optional*, defaults to True) : Whether to fail if you're missing keys or having unexpected ones. When false, the function simply returns missing and unexpected names.

device (`Union[str, int]`, *optional*, defaults to `cpu`) : The device where the tensors need to be located after load. available options are all regular torch device locations.

backend (`str`, *optional*, defaults to `"mmap"`) : Storage backend used to serve tensor bytes. `"mmap"` (default) and `"pread"` uses `pread(2)` to read tensor bytes.

**Returns:** `(missing, unexpected)

(List[str], List[str])`
`missing` are names in the model which were not modified during loading
`unexpected` are names that are on the file, but weren't used during
the load.

Loads a given filename onto a torch model.
This method exists specifically to avoid tensor sharing issues which are
not allowed in `safetensors`. [More information on tensor sharing](../torch_shared_tensors)

#### safetensors.torch.save_model[[safetensors.torch.save_model]]

```python
safetensors.torch.save_model(model: Module, filename: str, metadata: typing.Optional[typing.Dict[str, str]] = None, force_contiguous: bool = True, direct: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py#L147)

**Parameters:**

model (`torch.nn.Module`) : The model to save on disk.

filename (`str`) : The filename location to save the file

metadata (`Dict[str, str]`, *optional*) : Extra information to save along with the file. Some metadata will be added for each dropped tensors. This information will not be enough to recover the entire shared structure but might help understanding things

force_contiguous (`boolean`, *optional*, defaults to True) : Forcing the state_dict to be saved as contiguous tensors. This has no effect on the correctness of the model, but it could potentially change performance if the layout of the tensor was chosen specifically for that reason.

direct (`bool`, *optional*) : Whether to write the file directly to the disk, see `save_file`.

**Returns:** `FileLayout`

where the file holds each tensor, see `save_file`.

Saves a given torch model to specified filename.
This method exists specifically to avoid tensor sharing issues which are
not allowed in `safetensors`. [More information on tensor sharing](../torch_shared_tensors)
