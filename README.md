# ARC 论文代码实现

根据论文《Modular Prompt Engineering for Reasoning on ARC Benchmark》的定义，整理的清晰代码结构。

## 项目结构

```
.
├── template.py              # 提示模板系统（核心）
├── output_parser.py         # 鲁棒输出解析器
├── api_client.py            # DeepSeek API 客户端
├── arc_utils.py             # 数据加载和可视化工具
├── test_prompts.py          # 主测试脚本（可一键运行）
├── val.jsonl                # 验证集（30个任务）
├── val_hard.jsonl           # 困难验证集
└── results_interactive/     # 评估结果输出目录
```

## 核心模块说明

### 1. `template.py` - 提示模板系统

实现论文中的4种策略：

| 策略 | 类名 | 特点 |
|------|------|------|
| Baseline | `BaselinePromptTemplate` | 简单少量示例，无推理输出 |
| Verbose | `VerbosePromptTemplate` | 显式约束条件，无推理输出 |
| Chain-of-Thought | `CoTPromptTemplate` | 结构化推理步骤 |
| Spatial | `SpatialPromptTemplate` | 增强空间信息（Method 1） |
| Iterative | `IterativePromptTemplate` | 多轮迭代（Method 2） |

**关键接口**：
- `PromptTemplate.construct_prompt()` - 构建完整消息列表
- `_format_grid()` - 统一的网格格式化（所有策略共享）

### 2. `output_parser.py` - 鲁棒输出解析

论文 Section 3.1 描述的多阶段解析管道：

**阶段1**: 移除 Markdown 代码块标记
**阶段2**: 正则模式匹配提取2D整数列表
**阶段3**: 验证和选择（递归向后搜索）

验证标准：
- ✓ 有效JSON语法
- ✓ 类型正确性: `List[List[int]]`
- ✓ 非空结构: height > 0, width > 0
- ✓ 矩形性: 所有行宽度相同

**关键函数**：
```python
parse_output(text: str) -> Optional[List[List[int]]]
```

### 3. `api_client.py` - API客户端

封装 DeepSeek API 调用：

```python
config = APIConfig(
    api_key="sk-xxx",
    model="deepseek-chat",
    temperature=1.0,
    max_tokens=8192
)
client = APIClient(config)
response = client.chat_complete(messages)
```

### 4. `arc_utils.py` - 工具函数

- 数据加载: `load_jsonl()`, `get_task()`
- 错误管理: `load_wrong_cases()`, `save_wrong_case()`（Method 3）
- 可视化: `visualize_task()`, `visualize_single_strategy()`
- 精度计算: `compute_accuracy()`

### 5. `test_prompts.py` - 主运行脚本

实现论文的完整评估框架：

**16种策略组合**（$2^4$ 因子）：

```
ID | CoT | Spatial | MultiTurn | Augment | Accuracy
1  | -   | -       | -         | -       | 6/30 (20.0%) [Baseline]
...
16 | ✓   | ✓       | ✓         | ✓       | 19/30 (63.3%) [Full]
```

## 快速开始

### 安装依赖

```bash
pip install openai matplotlib
```

### 设置API密钥

```bash
export DEEPSEEK_API_KEY="sk-your-key-here"
```

或在命令行指定：
```bash
python test_prompts.py --api-key sk-xxx
```

### 运行单个策略

```bash
python test_prompts.py --strategy cot --verbose
```

输出示例：
```
Processing task 1/30...
  Task 0: ✓ (cot)
  Task 1: ✓ (cot)
  Task 2: ✗ (cot)
...
Results: 15/30 (50.0%)
```

### 运行完整的消融研究

```bash
python test_prompts.py --verbose
```

输出摘要表：
```
================================================================================
ABLATION STUDY RESULTS
================================================================================
ID  CoT    Spatial  MultiTurn  Augment  Accuracy     Correct/Total
1   -      -        -          -        20.0%        6/30
2   ✓      -        -          -        23.3%        7/30
...
16  ✓      ✓        ✓          ✓        63.3%        19/30
================================================================================
```

### 其他选项

```bash
python test_prompts.py \
  --validate-on val.jsonl      # 验证集文件
  --output-dir results/        # 结果输出目录
  --num-tasks 10               # 只评估前N个任务
  --dry-run                    # 演习模式（不调用API）
  --verbose                    # 打印详细信息
```

## 代码架构特点

### 1. 清晰的模块分离

- **template.py**: 提示工程逻辑
- **output_parser.py**: 输出解析逻辑
- **api_client.py**: API交互逻辑
- **arc_utils.py**: 数据处理逻辑
- **test_prompts.py**: 评估流程逻辑

### 2. 适当的注释

每个函数都有详细的docstring：
- 功能说明
- 参数描述
- 返回值说明
- 与论文对应的章节引用

### 3. 灵活的配置系统

通过 `StrategyConfig` 支持所有 $2^4 = 16$ 种组合：
```python
config = StrategyConfig(
    use_cot=True,
    use_spatial=True,
    use_multi_turn=True,
    use_augment=True
)
```

### 4. 统一的数据格式

所有策略使用标准的任务格式：
```python
{
    "train": [{"input": [...], "output": [...]}, ...],
    "test_input": [...],
    "ground_truth": [...]
}
```

## 论文对应关系

| 论文部分 | 代码位置 |
|---------|--------|
| Section 3.1: Output Parsing | `output_parser.py` |
| Section 3.2: Prompt Template | `template.py` (BaselinePromptTemplate) |
| Strategy 1: Verbose | `template.py` (VerbosePromptTemplate) |
| Strategy 2: CoT | `template.py` (CoTPromptTemplate) |
| Method 1: Spatial | `template.py` (SpatialPromptTemplate) |
| Method 2: Multi-turn | `test_prompts.py` (iterative strategy) |
| Method 3: Learn from Failure | `arc_utils.py` (wrong_case management) |
| Ablation Study | `test_prompts.py` (all 16 combinations) |

## 输出示例

### 单任务结果
```json
{
  "task_id": 0,
  "strategy": "cot",
  "config": {
    "id": 2,
    "cot": true,
    "spatial": false,
    "multi_turn": false,
    "augment": false
  },
  "prediction": [[0,1,2],[3,4,5]],
  "ground_truth": [[0,1,2],[3,4,5]],
  "correct": true,
  "raw_output": "..."
}
```

### 消融研究摘要
```json
{
  "cot_Y_spa_N_mt_N_aug_N": {
    "config": {...},
    "accuracy": 0.233,
    "accuracy_str": "23.3%",
    "correct": 7,
    "total": 30
  },
  ...
  "cot_Y_spa_Y_mt_Y_aug_Y": {
    "config": {...},
    "accuracy": 0.633,
    "accuracy_str": "63.3%",
    "correct": 19,
    "total": 30
  }
}
```

## 扩展性

### 添加新策略

1. 在 `template.py` 中继承 `PromptTemplate`
2. 实现 `system()` 和 `user()` 方法
3. 在 `PROMPT_REGISTRY` 中注册

### 更改模型

修改 `APIConfig`：
```python
config = APIConfig(
    model="gpt-4",  # 改为其他模型
    base_url="https://api.openai.com/v1"
)
```

### 支持新的输出格式

扩展 `output_parser.parse_output()` 来支持其他格式。

## 常见问题

**Q: 如何跳过已完成的任务？**
A: 使用 `load_completed_tasks()` 和 `save_result()`

**Q: 如何记录失败案例用于 Method 3？**
A: 使用 `save_wrong_case()` 保存，`load_wrong_cases()` 加载

**Q: 如何自定义输出网格格式？**
A: 修改 `_format_grid()` 函数

## 许可证

基于论文实现，遵循原论文许可证。

## 参考

论文: *Modular Prompt Engineering for Reasoning on ARC Benchmark*

正文引用标准：
- Section 3.1 (Output Parsing)
- Section 3.2 (Infrastructure)  
- Section 4.1 (Strategy 1: Verbose)
- Section 4.2 (Strategy 2: CoT)
- Section 5.1 (Method 1: Spatial)
- Section 5.2 (Method 2: Multi-turn)
- Section 5.3 (Method 3: Learn from Failure)
- Section 6 (Ablation Study)
