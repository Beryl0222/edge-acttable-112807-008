# 可微激活近似的分段制品与决策门限

input_domain 为闭区间。参考激活是 SiLU(x)=x/(1+exp(-x)) 或 ELU(x)=x（x>=0）与 exp(x)-1（x<0），配置选其一。runtime_thresholds 为报警分数的阈值，等于时触发。数值近似由项目自行选，任何断点按从右侧求导，域右端取左侧。decode_steps 给可用整数的物理步宽。residual 由独立支路给，与激活量处于相同单位。审计样本含训练输入、板读值及残差，报告的阈值保证需使用整个拟合域的误差，不能只查这些样本。 段数上限按非空线段计。decode_steps 按输入、输出、斜率的量纲顺序。未定比以当前设备校准集的输入与阈值对为分母。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。没有目标数值输出写在样本里。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
