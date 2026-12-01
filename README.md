# 可微激活近似的分段制品与决策门限

input_domain 为闭区间。参考激活是 SiLU(x)=x/(1+exp(-x)) 或 ELU(x)=x（x>=0）与 exp(x)-1（x<0），配置选其一。runtime_thresholds 为报警分数的阈值，等于时触发。数值近似由项目自行选，任何断点按从右侧求导，域右端取左侧。decode_steps 给可用整数的物理步宽。residual 由独立支路给，与激活量处于相同单位。审计样本含训练输入、板读值及残差，报告的阈值保证需使用整个拟合域的误差，不能只查这些样本。 段数上限按非空线段计。decode_steps 按输入、输出、斜率的量纲顺序。未定比以当前设备校准集的输入与阈值对为分母。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。

# curveops：曲线制备、算子执行与接入判断

`curveops` 把一次配方提交接成闭环：按 decode_steps 的整数格式制备分段
线性制品，对整个申报有效域认证误差上界，做接入判断，再执行板端算子或
训练侧敏感性分析。一次提交给出可用结果或明确拒绝依据。

```sh
python3 -m curveops                      # 执行 samples/capture.json 的全部分析请求
python3 -m curveops submit 配方.json      # 提交新配方（新的误差/段数/分析请求）
```

Python 入口：

```python
from curveops import submit, run_capture, Store, execute, judge, sensitivity
```

## 约定

- 制品只含整数系数：每段 `[x_code, y0_code, m_code]`，物理量为
  `x=x_code*输入步宽`、`y0=y0_code*输出步宽`、`斜率=m_code*斜率步宽`。
  第 i 段在 `[x_i, x_{i+1})` 上取 `y0_i + m_i*(x-x_i)`，末段延伸到域右端。
  段数上限按非空线段计。校验拒绝浮点系数与未申报字段，整数板卡不可能
  被隐藏的浮点网络冒充。
- 认证误差 = 全域 `sup |制品曲线 - 参考曲线|` 的上界（密集扫描 +
  Lipschitz 余量），覆盖整个申报有效域，而非只查校准点。
- 判别分数 = 量化激活 + 有符号残差。执行误差带 = 认证误差 + 输出步宽一半
  （板端输出取整）。带跨过任一报警阈值即不确定，送人工复核，不以近似
  中心值触发自动分拣。阈值等于分数时触发报警侧。
- 未定比的分母 = 当前设备校准集内落在申报域的 输入×阈值 对数；校准输入
  在入板时吸附到输入网格，保证针对实际服务的网格输入。
- 断点处从右侧求导，域右端取左侧。饱和区（域外）数值按板卡钳位、梯度
  按训练协议置 0。敏感性分析中曲线负责自身梯度，跨门限样本给出
  `trainable=False`，板端硬判不被当作可微概率。
- 制品身份 = 规范 JSON 的 sha256。设备端按身份加载（`Store.load` 重新
  校验并核对哈希），执行前再独立重新认证，核对读到的制品正是通过判断
  的那份；微调端从同一制品取导数与结点身份。

## 判断结果

`judge` 对每个档位返回 `admit` 或 `reject` 及失败项：
`segment_limit`（段数超预算）、`uniform_max_abs`（全域误差超申明）、
`undecided_rate`（报警侧未定比超上限）、`calibration_coverage`、
`domain_not_representable`。拒绝时 `supported` 给出仍能支持的范围：
可收缩的可服务物理区间（含其认证误差与未定比），或需要更精参数时的
诊断（可行误差带、所需输出步宽——可用独立资料换更精的参数后重新提交）。

## 分析请求

- `["runtime", 档位, 码张量]`：判断通过则执行板端算子，否则给拒绝依据。
- `["fit-domain", 档位, [lo, hi]]`：在收缩域上重新制备并判断。
- `["sensitivity", 档位, 输入张量]`：输出梯度、结点身份与训练可用性标志。
- `["change-thresholds", [阈值...]]`：用新阈值对所有档位重新判断。

## 提交新配方

`python3 -m curveops submit 配方.json`，字段：`target`、`input_domain`、
`decode_steps`、`runtime_thresholds`、`profiles`（每档 `board`、
`segment_limit`、`uniform_max_abs`、`undecided_rate_max`）、
`calibration`（`inputs`/`residuals`）、`tensors`、`queries`。

