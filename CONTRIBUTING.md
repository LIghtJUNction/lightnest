# 开发约定

## 环境与检查

使用 uv 管理 Python 3.13、项目虚拟环境和依赖。`pyproject.toml` 声明直接依赖，
`uv.lock` 固定完整依赖；Torch 使用官方 CPU 索引，与现有实验保持一致。
编译测试还需要 GCC、Clang、LLD、LLVM、bubblewrap 和 libseccomp；检查入口会在缺少这些工具时失败，避免静默跳过编译测试。
`archive/legacy/environment.json` 记录原实验环境，不代表当前机器的环境。

```bash
uv sync --locked
uv run --locked python tools/check.py
```

`tools/check.py` 统一执行源码树检查、Python 语法检查、新架构测试、归档回归和
template/cache/delta 测试。不需要外部权重，也不启动训练。
它不生成 Python 字节码；编译测试使用临时目录。

修改归档 Lean 规格或证明工具时，安装 `archive/legacy/formal/lean-toolchain` 指定的工具链，再执行：

```bash
uv run --locked python tools/check.py --lean
```

这会额外执行完整证明检查。普通 Python 测试通过不代表 Lean 证明已通过。
只运行某组测试时，使用对应复现文档里的命令；完整提交检查使用统一入口。
执行旧文档中的 Python 命令时，在命令前加 `uv run --locked`，即可使用项目环境。
修改依赖后执行 `uv lock`，将 `pyproject.toml` 和 `uv.lock` 一起提交。
`requirements.txt` 仅供旧工具兼容，由锁文件导出，不手工维护。依赖变更后同步更新：

```bash
UV_DEFAULT_INDEX=https://pypi.org/simple UV_INDEX=https://download.pytorch.org/whl/cpu \
  uv --no-config export --locked --no-hashes --no-emit-project --emit-index-url --output-file requirements.txt
```

## 目录与修改范围

- `lightnest/architecture/`：RGB、H-Net 和 Any2Any 架构。
- `lightnest/training/`：语料、训练和评估。
- `lightnest/rl/`：编辑循环、反馈和策略优化。
- `lightnest/runtime/`：ELF、隔离执行和 ISA 工具。
- `lightnest/self_hosting/`：自托管检查与统一调用。
- `archive/universal_native/`：原 Universal Machine v1，对照归档。
- `tests/`：按架构、训练、RL、运行时和自托管分组的当前测试。
- `archive/research/`：非当前主线研究代码及其专属测试和脚本。
- `tools/`：统一检查与源码树检查。
- `archive/legacy/`：历史架构、实验、测试、Lean 证明与文档；保留原内部相对结构。
- `archive/rpn3_rv32/`：本次历史任务预训练架构及其测试，用于对照和初始化。
- `docs/`：当前架构、实测结果和复现步骤，入口见 [文档导航](docs/README.md)。

新增 Python 代码使用四空格缩进、UTF-8 和 LF；编辑器设置见 `.editorconfig`。
迁移主线时同步迁移调用者；不为排版批量改写历史实验或来源快照。

## 实验资料与结论

完整 WeightLang 模型和迁移验证报告放在项目 `weights/<model>/`（已忽略），大型临时构建用 `.cache/weightlang/`。
其他权重、数据集、运行日志、原始结果、编译产物和缓存放在仓库外；不要用
`git add -f` 绕过忽略规则。外部资料说明见 [ARTIFACTS](archive/legacy/docs/ARTIFACTS.md)。
保留协议、源码来源和上游许可；来源未核实前不要自行添加项目许可证。

修改机制时运行对应行为测试。修改研究结论时提供冻结输入、预算、对照和验收证据；
区分单元测试、已有实验重放、新实验和模型晋升。历史报告保留当时的失败和限制，
新增结果另写文档，不覆盖旧记录或改写冻结哈希。

## WGT 架构

修改网络请编辑 `lightnest/architecture/wgt/`；Python 同名类是公共接口占位，导入时由 WGT 定义替换。
使用本地 `../WeightLang/WeightLang/python` SDK 与共享 Rust 前端的 `target torch` 扩展，应用模型入口为 `lightnest/architecture/wgt/<组件>/model.wgt`。详见 [迁移说明](docs/weightlang.md)。

架构实验统一放在 `experiments/`，遵循[实验目录约定](experiments/README.md)。当前状态只更新 `experiments/STATUS.json`，完成的轮次保留精简报告与源码快照并归档。
