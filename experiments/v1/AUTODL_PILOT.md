# AutoDL：满网格新数据9例小试跑

只上传 `full_grid_pilot9.zip`。压缩包内仅有9例冻结一般组样本、求解器和本次运行脚本，不含历史样本或本地试跑结果。

在 AutoDL 的 `/root` 目录执行：

```bash
cd /root
unzip -n full_grid_pilot9.zip
cd full_grid_pilot9
python3 -m pip install -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple -r requirements.txt
python3 experiments/v1/run_pilot.py --prepare-only
python3 experiments/v1/run_pilot.py --workers 6 | tee pilot9.log
python3 experiments/v1/audit_pilot.py --require-complete
cat results/v1_pilot9/summary.json
```

每例最多8个初值，达到数值秩下界后提前停。每例上限分别为4次900秒、8次3600秒、12次10800秒。每个已完成初值都会立即写入 `results/v1_pilot9/starts/`。超时例会保留已完成初值与最佳有效分解，状态为 `timeout` 或 `partial_success`；不能把后者计作搜索完全完成。

如 SSH 中断或进程意外停止，原命令可重跑以跳过已生成的整例结果。若要明确给超时或中断的未完成例增加一轮同样的时间预算，使用：

```bash
python3 experiments/v1/run_pilot.py --workers 6 --resume-timeouts | tee -a pilot9.log
```

下载结果：

```bash
zip -r pilot9_results.zip results/v1_pilot9 pilot9.log
```

把 `pilot9_results.zip` 下载回本地即可分析；无需重新下载源码和输入。`audit_pilot.py --require-complete` 检查9个整例结果是否都存在，并独立重建每个有效分解的矩与普通多项式系数。超时也算一个已结束的整例，但不代表全部初值已完成。
