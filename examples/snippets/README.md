# snippets — 环境自检小脚本

> 这些文件原来放在 `tests/` 里，但它们**不是测试**：没有断言、不参与 `pytest`、各自打印结果给人看。
> 混在 `tests/` 里的后果是"跑一遍测试"变成"跑一遍还要求人配好 nltk 数据目录"——所以单独收在这里。

| 脚本 | 干什么 | 需要什么 |
|---|---|---|
| `pytorch_test.py` | 打印 torch 版本、CUDA 是否可用、GPU 数量与型号 | `torch` |
| `nltk_test.py` | 用 nltk 做句子切分，验证分词数据可用 | `nltk` + 本地 `nltk_data` |
| `ntlk_download.py` | 演示 `nltk.data.path` 的手动挂载方式 | `nltk` |
| `ntlk_install_test.py` | 最小验证：`word_tokenize` 能否跑通 | `nltk` |
| `serp_test.py` | 用 SerpAPI 跑一次搜索（付费服务，可选） | `langchain-community` + `SERPAPI_API_KEY` |

## 注意

`nltk_test.py` 与 `ntlk_download.py` 里写死了一个本机路径 `F:\DependencyPackages\llmRepository\nltk_data`。
那是原作者机器的路径，**换机器必然失效**。正确做法是把 `nltk_data` 放到 nltk 默认搜索路径（如 `%APPDATA%\nltk_data`），
或改掉这两处硬编码路径。这属于"当时图快"留下的债，不影响其他示例。

跑法（仓库根目录）：

```bash
python examples/snippets/pytorch_test.py
python examples/snippets/serp_test.py
```

真正的自动化测试在仓库根的 `tests/`，用 `python -m pytest tests -q` 执行。
