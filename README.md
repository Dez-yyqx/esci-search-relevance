# ESCI 商品搜索：混合召回、重排序与受控实验

基于 Amazon ESCI 的离线搜索相关性实验。先比较 BM25、Dense、RRF，再用预训练 CrossEncoder 重排序；通过验证集确定方案，最后在固定留出测试查询上评估。

## 真实测试结果

固定 50,000 商品、200 条 US 英文测试查询，Top-100 候选。

| 方法 | 已标注 E Recall@100 | NDCG@10 |
|---|---:|---:|
| BM25 | 0.78853 | 0.57723 |
| Dense | 0.80622 | 0.55007 |
| RRF Hybrid | 0.84596 | 0.60280 |
| Hybrid + 预训练 CrossEncoder | 0.84596 | 0.69182 |

Hybrid 相比 BM25 的 Recall 相对提升 7.28%，绝对增加 0.05743；逐查询配对 bootstrap 95% 差值区间 [0.03612, 0.07928]。CrossEncoder 相比 Hybrid 的 NDCG 相对提升 14.77%，绝对增加 0.08902；区间 [0.06612, 0.11188]。

原始证据：[测试结果](results/summary_test.json)、[验证结果](results/summary_val.json)、[逐查询指标](results/per_query)、[测试协议](results/test_protocol.json)。student 指预训练 CrossEncoder，不是蒸馏学生。

## 实验设计与负面结果

1000 训练查询，200 验证查询，200 测试查询；训练分支使用种子 42/43/44。最终未微调的固定方案不需要重复训练三个种子。训练与验证按标准化查询隔离，官方测试查询从训练侧排除。训练负例只使用当前查询已标注 I，未知商品不直接当负例。

验证集三种子平均 NDCG：随机负例 0.58484，困难负例 0.55530；纯监督 0.71192，蒸馏 0.71256。困难负例退化；蒸馏各种子的配对区间均包含零。Qwen3 教师未表现出明确的整体优势，因此最终保留 Hybrid + 预训练 CrossEncoder，不声称蒸馏有效或加速。

## 流程

```mermaid
flowchart LR
  Q[查询] --> B[BM25]
  Q --> D[MiniLM Dense / FAISS FlatIP]
  B --> R[RRF Top-100]
  D --> R
  R --> C[预训练 CrossEncoder]
  C --> O[排序结果]
```

## 复现

使用兼容的 CUDA PyTorch 环境；其余依赖见 requirements.txt。实际云端硬件为单卡 RTX 4090，记录见 results/environment.json。请预留足够本地磁盘，不要将缓存和模型放在仅 5GB 的挂载点。

```bash
python -m pip install -r requirements.txt
python -m unittest test_manage test_experiment -v
python download_data.py
bash run.sh config.json
# 完成验证后，固定方案执行测试：
python evaluate_frozen_test.py
```

默认配置使用官方模型仓库名，需访问模型下载服务；离线可将三个模型字段改为完整本地模型目录后开始一个新实验。仓库不附带权重或数据。SentenceTransformer目录必须包含modules.json引用的Pooling配置。

发布配置仅把原云端本地模型路径改为仓库名；results/config.lock.json保留历史运行配置。results是只读证据，不要将它当作新运行的runs目录或覆盖其中的锁。模型版本、硬件、依赖变化可能导致结果不同；本仓库没有声称已实现跨机器逐位复现。

## 代码入口

- experiment.py：固定划分、召回、负例对照、监督/蒸馏、缓存、断点、指标及延迟。
- evaluate_frozen_test.py：只评估已选方案，不重新训练或测试集选型。
- production.py：Qwen3 yes/no log-odds适配和索引组件。
- manage.py：report从验证JSON生成报告；shrink另存缩减配置。
- service.py / benchmark.py：可选HTTP接口与压测工具。

HTTP服务是另一个工程演示入口，不自动等同于离线RRF实验流水线。现有benchmark.json只计量微调学生的分词+重排序，非最终模型或完整HTTP搜索延迟；不声称生产级吞吐。

## 局限

商品库包含所选train/val/test查询的已标注商品，是受标注约束的抽样库，不是全库或自然流量评估。未标注候选按零收益处理；最终测试Top-10未标注比例29.05%。只处理US英文，数据规模有限，无线上A/B测试、业务CTR或GMV收益。

NDCG使用E/S/C/I收益1/0.1/0.01/0；Recall只统计已标注E。测试结果不用于继续选型。后续优先验证全库泛化、标注覆盖、最终模型性能，而不是追求无证据的蒸馏提升。

## 来源

数据：[Amazon ESCI](https://github.com/amazon-science/esci-data)。模型：sentence-transformers/all-MiniLM-L6-v2、cross-encoder/ms-marco-MiniLM-L6-v2、Qwen/Qwen3-Reranker-0.6B。数据和模型依各自上游条款使用，本仓库不重新分发原始数据/权重。发布前需确认项目代码的来源与授权；本整理未擅自添加开源许可证。

更多说明：[面试介绍与局限](docs/INTERVIEW.md)。
