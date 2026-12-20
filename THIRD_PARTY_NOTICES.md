# Third-party notices

nemochonk-volta's own code (the dedicated Volta engine in fn/nemochonk/, the
OpenAI-compatible server in tools/fnfl-nemochonk-server/ and the
parity/benchmark tool in tools/fnfl-nemochonk-parity/) is
Copyright (c) 2026 Chris / KD0CQ - TheMadCatter and is licensed under the
MIT + NO CLAUDE License (MITNC-1.0, SPDX-License-Identifier: LicenseRef-MITNC-1.0);
see [LICENSE](LICENSE).

The repository also contains code from other projects. That code keeps its
original copyright notices and stays under its own license, which is the MIT
License in every case below. MITNC-1.0 does not apply to it and does not
replace or modify those licenses. See also [NOTICE](NOTICE).

## Components

| Path | Component | Origin | License | Copyright |
| --- | --- | --- | --- | --- |
| src/, include/, ggml/ | llama.cpp tokenizer and library sources, ggml CPU base library | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (via Chinook / FNFL) | MIT | Copyright (c) 2023-2026 The ggml authors; contributors listed in [AUTHORS](AUTHORS) |
| src/llama-vocab.cpp (in part) | tokenizer code adapted from ggllm.cpp | [cmp-nct/ggllm.cpp](https://github.com/cmp-nct/ggllm.cpp) | MIT | as noted in the file |
| cmake/, CMakeLists.txt, tools/CMakeLists.txt, vendor/CMakeLists.txt | build scripts | ggml-org/llama.cpp (via Chinook / FNFL), trimmed for nemochonk-volta | MIT | Copyright (c) 2023-2026 The ggml authors |
| fn/borrowed/ | GGUF reader and LoRA merge (CPU) | [Chinook](https://github.com/danexpo/chinook) and [FNFL](https://github.com/bitexploder/fnfl-v100) | MIT | as in the upstream Chinook / FNFL repositories |
| fn/fnfl.h, fn/cache_settings.h | shared engine interface and settings headers | Chinook and FNFL | MIT | as in the upstream Chinook / FNFL repositories |
| fn/CMakeLists.txt, fn/tools/check-includes.py | engine build rules and include checks, trimmed from the Chinook / FNFL fn/ build | Chinook and FNFL | MIT | as in the upstream Chinook / FNFL repositories |
| .clang-format, .clang-tidy, .ecrc, .editorconfig | style and lint configuration | llama.cpp (via Chinook / FNFL) | MIT | Copyright (c) 2023-2026 The ggml authors |
| vendor/cpp-httplib/ | cpp-httplib | [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) | MIT | Copyright (c) 2017 yhirose (source headers: Copyright (c) 2026 Yuji Hirose) |
| vendor/nlohmann/ | JSON for Modern C++ | [nlohmann/json](https://github.com/nlohmann/json) | MIT | Copyright (c) 2013-2025 Niels Lohmann |
| AUTHORS | llama.cpp contributor list | ggml-org/llama.cpp | MIT | The ggml authors and contributors |

The upstream Chinook and FNFL repositories carry the MIT License with the
notice "Copyright (c) 2023-2026 The ggml authors".

## llama.cpp / ggml, Chinook and FNFL: MIT License

~~~text
MIT License

Copyright (c) 2023-2026 The ggml authors (llama.cpp / ggml)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## cpp-httplib: MIT License

The full text is also in [vendor/cpp-httplib/LICENSE](vendor/cpp-httplib/LICENSE).

~~~text
The MIT License (MIT)

Copyright (c) 2017 yhirose

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## nlohmann/json: MIT License

The full text is also in [licenses/LICENSE-jsonhpp](licenses/LICENSE-jsonhpp).

~~~text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## Model weights

The model weights are not part of this repository. Mistral 5 Nano
(mistralai/NemoChonk-Nano-95B-A7B-Preview) is released by Mistral under the
Mistral 5 Ecosystem Open-Weight License, which applies to the weights
separately.

## Earlier releases

nemochonk-volta releases up to and including v0.1.0 were published under the
MIT License. Copies already distributed under MIT remain available under MIT.
