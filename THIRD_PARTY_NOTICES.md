# Third-party notices

The FastGRNN equations and initialization in the recurrent trainer follow
[Microsoft EdgeML's FastGRNNCell](https://github.com/microsoft/EdgeML/blob/master/pytorch/edgeml_pytorch/graph/rnn.py).
LearnedFilter combines its input/recurrent affine matrices and adds temporal
readout and incremental execution. The upstream notice is retained below.

[Upstream license](https://github.com/microsoft/EdgeML/blob/master/License.txt):

```text
Edge Machine Learning

Copyright (c) Microsoft Corporation

All rights reserved.

MIT License
Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the ""Software""), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.
THE SOFTWARE IS PROVIDED *AS IS*, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH
THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

Speech Commands v0.02 is by Pete Warden and is licensed under CC BY 4.0. The
[dataset documentation](docs/data.md) links the source and license. Audio and the
user's white paper are not redistributed. Python, PyTorch, NumPy, BLAS and compiler
packages are external dependencies with their respective licenses; their binaries
are not bundled in this repository.
