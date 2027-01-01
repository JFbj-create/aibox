# aibox

aibox 是基于 Strata v0.2.34 MIT 源码开发的 Windows 本地 AI 工作台，原客户端名称为 Basalt。仓库现名为 JFbj-create/aibox，保留历史提交和发行版本。

支持本地模型管理、对话、多个推理引擎、模型市场、ComfyUI 工作流和可选工具。Basalt、Strata、llama.cpp 是随包核心引擎，其余组件在安装器或设置里按需安装。

当前版本 **0.2.47**。Windows 安装包、源码、更新说明和 SHA-256 清单位于本仓库 Releases；详细更新内容见 [更新说明.md](更新说明.md)。

源码入口：

- project/host：React 界面与 Node App Host。
- project/desktop/src-tauri：Windows 桌面程序。
- project/scripts：安装器、生命周期和打包工具。
- native/basalt-0.11.0：现有本地 Basalt 原生修改。
- build/rebuild.ps1：本地紧凑安装包构建入口。

升级继续识别 BasaltLauncher 用户数据目录和旧安装标记。安装包的正常卸载会清理当前用户聊天、设置与缓存；升级替换保留个人数据。安装目录外的独立模型库与系统共享工具保持原清理范围。

保留 Strata 上游和各组件的原作者、来源与许可证。详见 [project/LICENSE](project/LICENSE)、[project/SOURCE-NOTES.md](project/SOURCE-NOTES.md) 以及 THIRD-PARTY-NOTICES.md。原仓库 CC0 文本如有保留，不替代第三方许可证。

运行库、模型、个人配置、聊天、编译结果和依赖缓存不包含在源码归档中。原生修改的架构范围和验证限制见更新说明，不将模拟上下文验证等同于所有设备上的真实百万词元性能验证。


## 最新源码补充

本源码包含发布安装包之后的模型参数兼容修复：按实际二进制与模型识别 KV 格式，将不支持的 NVFP4 兼容到受支持且不降低精度的格式；补齐 Basalt 参数页、原生动态池和保存按钮。自动调优按模型实际能力生成参数候选。

本次只更新源码；现有 0.2.47 安装包没有重新构建。详细变更和验证限制见 `docs/模型参数兼容修复.md`。不将参数与内存规划检查等同于实际模型加载成功。

增加 `native/swiftfetch`，保留本地下载引擎的现有 Rust 源码与许可。`project/host/package-lock.json`、`project/desktop/package-lock.json`、原生 Cargo 锁文件及已有第三方校验清单保留。

## 本机目录

- `G:/balast/源码`：本次可上传的干净源码及 Git 工作区。
- `G:/balast/work/project`：原开发与构建环境，迁移时清理可重新生成的 target、node_modules 和 Python 缓存。
- `G:/balast/发布`：安装包与本次源码压缩包。
- `G:/balast/文档`：交付说明与验收文件。
- `G:/balast/历史归档`：旧版本与历史源码备份。
- `G:/vd`：从 F 盘完整迁移的独立 VortexDL 目录，不属于本 aibox 仓库。

本机旧路径保留目录联接以兼容已有脚本，实际数据位于 G 盘。下载运行库或模型、配置引擎和制作安装包仍需要对应的运行组件；纯源码归档不包含它们。
