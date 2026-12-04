<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 形式证明（精益 4）

Hub 在所有存储库中原生渲染 [Lean 4](https://lean-lang.org/) (`.lean`) 文件，并带有语句视图、大纲侧边栏和 Lean 4 语法突出显示。

![A Lean 4 file on the Hub in Statements view (light mode), showing KaTeX-rendered docstrings, highlighted theorem signatures, folded proof toggles, and the Outline sidebar.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/lean-statements.png)

## 报表视图

在 **文件和版本** 中打开 `.lean` 文件或 [Storage Bucket](./storage-buckets) 默认情况下会显示其 **语句** 视图，因此您可以阅读文件定义和证明的内容，而无需滚动过去的长证明：

- **KaTeX 文档字符串：** `/-- ... -/` 文档字符串呈现内联 (`$...$`) 并显示 (`$$...$$`) 数学、代码和链接。
- **可折叠校样和正文：**校样（`theorem`、`lemma`、`example`）和定义（`def`、`abbrev`、`structure`、`inductive`、...）保持折叠在切换开关后面。
- **未完成的校样：** `sorry`、`admit` 和 `#exit` 以红色突出显示，因此间隙会立即凸显出来。

单击任意 **proof** 或 **body** 切换以将其内联展开：

![Expanded proofs inside Statements view (light mode), showing sorry highlighted in red and a 17-line Lean 4 proof expanded inline.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/lean-proof-expanded.png)

在公共文件上尝试一下：

- [ErdosProblems/1.lean](https://huggingface.co/datasets/nielsr/formal-conjectures/blob/main/lean_project/FormalConjectures/ErdosProblems/1.lean) — KaTeX 文档字符串、折叠校样和 `sorry`
- [CubicQuartic.lean](https://huggingface.co/datasets/humanfia-lab/lean-eval-source/blob/main/problems/abel_ruffini/Submission/CubicQuartic.lean) — 三次和四次公式的多行证明
- [ChallengeDeps.lean](https://huggingface.co/datasets/humanfia-lab/lean-eval-source/blob/main/problems/annulus_theorem_dim_four/ChallengeDeps.lean) — `abbrev`、`def` 和 `structure` 声明

## 概要

在桌面上，粘性**大纲**侧边栏列出了每个声明及其种类和行号。单击任意条目可直接跳转到该条目 (`#L<line>`)，或单击声明的行号以获得可共享链接。

## 全视图单击右上角切换器中的 **完整**，或将 `?code=true` 附加到 URL，以查看包含 Lean 4 语法突出显示、行号和大纲侧边栏的完整文件。从完整视图复制的线路链接保留 `?code=true`（例如，`1.lean?code=true#L54`）。

![A Lean 4 file on the Hub in Full view (light mode), showing Lean 4 syntax highlighting, red sorry highlighting, line numbers, and the Outline sidebar.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/lean-full-view.png)

## Markdown 代码块

Lean 4 语法突出显示也适用于使用 `lean` 或 `lean4` 代码围栏的模型卡、数据集卡、空间卡、讨论和拉取请求：

````markdown
```精益
/-- 每个自然数加零就是它本身。 -/
定理 add_zero_example (n : ℕ) : n + 0 = n := by
  精确 Nat.add_zero n
```
````

### 数据集下载统计
https://huggingface.co/docs/hub/datasets-download-stats.md