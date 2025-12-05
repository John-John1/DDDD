import os
import time
from dataclasses import dataclass
from typing import List
import dspy
import mlflow
import mlflow.dspy

# =========================
# 0) 基础配置
# =========================
# 选择你的 LLM
os.environ["DEEPSEEK_API_KEY"] = "xxxxx"

lm = dspy.LM(
    "openai/deepseek-chat",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    api_base="https://api.deepseek.com/v1"
)
#全局选择模型
dspy.configure(lm=lm)
#autolog是MLflow专门用于Mlflow和DSPY连接的模块,调用这个模块MLflow后，它会监视下面的代码（但不会自动启动网页服务）
mlflow.dspy.autolog()

# =========================
# 1) 定义任务：标签
# =========================
#定义标签的输入输出标准，输入为文本，输出为情绪类别
class SentimentSignature(dspy.Signature):
    text = dspy.InputField(desc="输入一段文本")
    sentiment = dspy.OutputField(
        desc="主要或复合情绪，如 joy, anger, fear, neutral，或组合如 'joy and trust'", prefix="emotion"

# =========================
# 2) 模块定义
# =========================
#形参为dspy.Module，代表了创建的新模块是继承于DSPY的模块的，也就是新模块是一个新的DSPY模块
class SentimentModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(SentimentSignature)
    #forward作为骨架和流程代连接线，调用模块做的方法
    def forward(self, text: str):
        return self.predict(text=text)

# =========================
# 3) 数据集与指标
# =========================
#语法糖
@dataclass
class Example:
    text: str
    label: str
#上面那个等价于
#class Example:
   #def __init__(self, text: str, label: str):
  #     self.text = text
  #     self.label = label

 #  def __repr__(self):
   #    return f"Example(text={self.text!r}, label={self.label!r})"
#这个是初始化训练标准，优化器会利用这个去优化模块
def small_dataset() -> List[Example]:
    return [
        Example("我只是想把事情做好，结果还被批评。", "disappointment and helplessness"),
        Example("明明是为了工作更好，却被当成多此一举。", "sadness and frustration"),
        Example("不是生气，只是有点心寒。", "sadness and restraint"),
        Example("我以为努力就能被理解。", "regret and disappointment"),
        Example("笑着说没关系，其实很难过。", "sadness and suppression"),
    ]
#给优化器定义一个打分标准，形参是正确答案和模块推算出来的
def accuracy_metric(example, pred_sentiment: str) -> int:
    #获取exampel的属性，也就是有标准答案就直接用，没有就
    gold = getattr(example, "label", None) or getattr(example, "sentiment", None)
    #.strip()去掉空格，.lower()转成小写
    gold = (gold or "").strip().lower()
    pred = (pred_sentiment or "").strip().lower()
    #因为是等或不等而不是相似度，所以不用余弦相似度比较
    return int(gold == pred)

# =========================
# 4) 优化流程
# =========================
#输入训练集和验证集，输出一个优化过的模块
def optimize_module(trainset: List[Example], valset: List[Example]) -> dspy.Module:
#嵌套函数是过滤作用，用过滤后的纯情绪调用打分函数
    def metric_fn(ex, out_obj) -> int:
        return accuracy_metric(ex, getattr(out_obj, "sentiment", ""))
# 定义一个没被优化过的情感分析模块
    base_module = SentimentModule()
# 选择一个优化器（不同的优化器适配的场景有所不同，这里推荐MIPROv2 ）
    optimizer = dspy.MIPROv2(
    #定义评分标准
        metric=metric_fn,
    #优化器自动生成多个提示词和提示例子
    #自动化程度有4个档次None, 'light', 'medium', 'heavy'
        auto="medium",
    )
#循环，把自己定义的输入，目标标签转化为dspy能识别的输入，目标
    train_examples = [
        dspy.Example(text=e.text, sentiment=e.label).with_inputs("text")
        for e in trainset
    ]
    val_examples = [
        dspy.Example(text=e.text, sentiment=e.label).with_inputs("text")
        for e in valset
    ]
# 让optimizer利用训练集和验证集去优化模块base，生成一个新的模块optimized_module
#compile是优化器的核心方法，基于现有的训练集和验证集对模块进行多次测试，以便模型选择最好的参数
    optimized_module = optimizer.compile(
    #初始模块
        base_module,
        trainset=train_examples,
        valset=val_examples,
        #对所有许可页面选择否
        requires_permission_to_run=False,
    )
    return optimized_module

# =========================
# 5) 评估函数
# =========================
def evaluate(module: dspy.Module, dataset: List[Example]) -> float:
#创建一个空列表，为了存放每一次的得分
    scores = []
#便利每一个样本
    for ex in dataset:
    #一次产生一个base的变种，用这个来预测
        out = module(ex.text)
        #用这个函数accuracy_metric来对比预测结果和正确标签
        scores.append(accuracy_metric(ex, getattr(out, "sentiment", "")))
        #求准确率的平均值
    return sum(scores) / max(len(scores), 1)

# =========================
# 6) 主流程（带自学习逻辑）
# =========================
def main():
    save_path = "optimized_sentiment_v2"
    #把用户的输入标签和文本记录在表格
    feedback_data: List[Example] = []

    # ✅ 加载或初始化模块
    if os.path.exists(save_path):
        print(f"[Load] 已检测到优化模型，直接加载: {save_path}")
        module = dspy.load(save_path)
    else:
    #把基础训练内容返回到data
        data = small_dataset()
        #把基础训练内容划分为训练集和验证集
        trainset, valset = data[:3], data[3:]
        #初始化一个初始模块
        baseline = SentimentModule()
        #评估一下基础模块
        base_acc = evaluate(baseline, valset)
        print(f"[Baseline] Val Accuracy = {base_acc:.3f}")

        print("[Optimizer] Start optimizing ...")
        #记录一下当前时间
        t0 = time.time()
        #运行优化模块函数，用优化器dspy.MIPROv2把模块优化
        module = optimize_module(trainset, valset)
        print(f"[Optimizer] Done in {time.time()-t0:.1f}s")
        #看一下优化后的效果
        opt_acc = evaluate(module, valset)
        print(f"[Optimized] Val Accuracy = {opt_acc:.3f}")
        module.save(save_path, save_program=True)

    # ✅ 主交互循环
    print("\n进入自学习情绪识别系统。输入一句话试试看！")
    while True:
        user_text = input("\n请输入一句话（或输入 exit 退出）：").strip()
        if user_text.lower() in ["exit", "quit", "q"]:
            print("退出程序。")
            break
        
        #调用优化后的模块进行干活
        result = module(user_text)
        #取出判断就结果里的情感属性，也就是取出最终结果
        sentiment = getattr(result, "sentiment", "unknown")
        print(f"→ 判定结果：{sentiment}")

        feedback = input("这个判断正确吗？(y/n)：").strip().lower()
        if feedback == "n":
            correct_label = input("那正确答案是？：").strip()
            feedback_data.append(Example(user_text, correct_label))
            print("✅ 已记录反馈样本。")

        # 每积累 1 条反馈后自动优化一次
        if len(feedback_data) >= 1:
            print("\n[Re-Optimize] 收集到 1 条新样本，开始自我优化 ...")
            data = small_dataset() + feedback_data
            trainset, valset = data[:int(0.7*len(data))], data[int(0.7*len(data)):]
            optimized = optimize_module(trainset, valset)
            optimized.save(save_path, save_program=True)
            module = optimized
            feedback_data = []
            print("[Re-Optimize] ✅ 模块已自我进化完毕并重新加载！")

    print("\n[MLflow] 查看追踪：运行 → mlflow ui --port 5000")
    print("然后访问 http://127.0.0.1:5000")
#__name__在程序运行时会被自动分配的变量，当==__main__,代表直接运行，当==__auto_sentiment_lab__代表被间接运行
#当直接运行才会调用主函数
if __name__ == "__main__":
    main()