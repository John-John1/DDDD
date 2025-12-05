"""
hierarchical_sentiment_pipeline.py
这是一个分层情绪分析管线
每个模块完成一个子任务，输出作为下一个模块的输入
最终输出情绪分类和解释
"""

import os  # 导入操作系统模块，用于环境变量和文件操作
import time  # 导入时间模块，用于记录运行时间
import json  # 导入 JSON 模块，用于读写反馈数据
from dataclasses import dataclass  # 用于创建简单的数据类存储样本
from typing import List, Optional, Dict, Any  # 类型注解，增强代码可读性

import dspy  # DSPy 框架，用于创建模块化 AI 管线
import mlflow  # MLflow 框架，用于追踪训练和优化
import mlflow.dspy  # DSPy 与 MLflow 的集成，支持自动记录

# 设置 DeepSeek 的 API Key，用于调用 LLM 模型
os.environ.setdefault("DEEPSEEK_API_KEY", "replace_with_your_key")

# 初始化 LLM 对象，指定模型和 API
lm = dspy.LM(
    "openai/deepseek-chat",  # 模型名称
    api_key=os.environ["DEEPSEEK_API_KEY"],  # 使用环境变量存储的 API Key
    api_base="https://api.deepseek.com/v1"  # DeepSeek 的 API 地址
)

# 配置 DSPy 使用刚刚初始化的 LLM 模型
dspy.configure(lm=lm)

# 开启 MLflow 的自动追踪，让后续优化和训练过程被记录
mlflow.dspy.autolog()

# 定义情绪提取模块的输入输出结构
class EmotionExtractionSignature(dspy.Signature):
    # 输入字段是原始文本
    text = dspy.InputField(desc="输入原始文本")
    # 输出字段是提取的情绪要素，以逗号分隔
    emotions = dspy.OutputField(desc="提取文本中所有可能的情绪要素 逗号分隔")

# 定义情绪强度预测模块的输入输出结构
class EmotionIntensitySignature(dspy.Signature):
    # 输入字段为上一步提取的情绪要素
    emotions = dspy.InputField(desc="前一模块提取的情绪要素")
    # 输入字段为原始文本
    text = dspy.InputField(desc="原始文本")
    # 输出字段为情绪强度，可以是 low/medium/high 或 0~1
    intensity = dspy.OutputField(desc="情绪强度 low medium high 或 0~1")

# 定义情绪分类模块的输入输出结构
class SentimentSignature(dspy.Signature):
    # 输入原始文本
    text = dspy.InputField(desc="原始文本")
    # 输入情绪要素
    emotions = dspy.InputField(desc="前置模块输出的情绪要素")
    # 输入情绪强度
    intensity = dspy.InputField(desc="前置模块输出的情绪强度")
    # 输出最终情绪分类或复合标签
    sentiment = dspy.OutputField(desc="最终情绪分类或复合标签")

# 定义情绪判定解释模块的输入输出结构
class SentimentReasoningSignature(dspy.Signature):
    # 输入原始文本
    text = dspy.InputField(desc="原始文本")
    # 输入最终情绪分类
    sentiment = dspy.InputField(desc="前置模块输出的最终情绪")
    # 输出解释为什么会得出这个情绪
    reasoning = dspy.OutputField(desc="对情绪判定的简要解释")
# 定义断言函数
def sentiment_reward(output):
    return 1.0 if getattr(output,"sentiment","") in {"positive","negative","neutral"} else 0.0

def emotion_extraction_reward(output):
    return 1.0 if isinstance(getattr(output,"emotions",""), str) else 0.0

def emotion_intensity_reward(output):
    val = getattr(output,"intensity","")
    if isinstance(val,(int,float)):
        return 1.0 if 0.0<=val<=1.0 else 0.0
    elif isinstance(val,str):
        return 1.0 if val.lower() in {"low","medium","high"} else 0.0
    return 0.0

def sentiment_reasoning_reward(output):
    return 1.0 if isinstance(getattr(output,"reasoning",""), str) and getattr(output,"reasoning","").strip() else 0.0

# 定义情绪提取模块
class EmotionExtractor(dspy.Module):
    def __init__(self):
        super().__init__()  # 调用父类初始化
        self.predict = dspy.Predict(EmotionExtractionSignature)

    # 前向调用方法，输入文本输出情绪要素
    def forward(self, text: str):
        # 使用 Refine 包装预测，实现断言机制
        refined = dspy.Refine(self.predict,reward_fn=emotion_extraction_reward,max_attempts=3)(text=text)
        return refined

# 定义情绪强度预测模块
class EmotionIntensity(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(EmotionIntensitySignature)

    # 前向调用方法，输入文本和情绪要素输出强度
    def forward(self, text: str, emotions: str):
        refined = dspy.Refine(self.predict,reward_fn=emotion_intensity_reward,max_attempts=3)(text=text,emotions=emotions)
        return refined

# 定义情绪分类模块
class SentimentClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(SentimentSignature)

    # 前向调用方法，结合文本、情绪要素和强度输出最终情绪
    def forward(self, text: str, emotions: str, intensity: str):
        refined = dspy.Refine(self.predict,reward_fn=sentiment_reward,max_attempts=3)(text=text,emotions=emotions,intensity=intensity)
        return refined

# 定义情绪判定解释模块
class SentimentReasoner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(SentimentReasoningSignature)

    # 前向调用方法，输入文本和分类结果输出解释
    def forward(self, text: str, sentiment: str):
        refined = dspy.Refine(self.predict,reward_fn=sentiment_reasoning_reward,max_attempts=3)(text=text,sentiment=sentiment)
        return refined

# 定义完整的分层管线模块
class HierarchicalSentimentSystem(dspy.Module):
    # 可以传入一个优化好的分类模块，否则会新建
    def __init__(self, sentiment_module: Optional[SentimentClassifier] = None):
        super().__init__()
        # 初始化情绪提取模块
        self.extractor = EmotionExtractor()
        # 初始化情绪强度预测模块
        self.intensity = EmotionIntensity()
        # 初始化分类模块
        self.sentiment = sentiment_module or SentimentClassifier()
        # 初始化判定解释模块
        self.reasoner = SentimentReasoner()

    # 前向调用方法，依次调用每个模块
    def forward(self, text: str) -> Dict[str, Any]:
        # 提取情绪要素
        extracted = self.extractor(text=text)
        emo = getattr(extracted, "emotions", "").strip()
        # 预测情绪强度
        intensity_out = self.intensity(text=text, emotions=emo)
        intensity_val = getattr(intensity_out, "intensity", "").strip()
        # 根据提取的情绪要素和强度做最终分类
        sentiment_out = self.sentiment(text=text, emotions=emo, intensity=intensity_val)
        sentiment_val = getattr(sentiment_out, "sentiment", "").strip()
        # 输出分类理由
        reason_out = self.reasoner(text=text, sentiment=sentiment_val)
        reason_val = getattr(reason_out, "reasoning", "").strip()
        # 返回整个管线结果
        return {
            "emotions": emo,
            "intensity": intensity_val,
            "sentiment": sentiment_val,
            "reasoning": reason_val
        }

# 定义样本数据类
@dataclass
class Example:
    text: str  # 样本文本
    label: str  # 目标情绪标签

# 构建小数据集
def small_dataset() -> List[Example]:
    return [
        Example("我只是想把事情做好，结果还被批评。", "disappointment and helplessness"),
        Example("明明是为了工作更好，却被当成多此一举。", "sadness and frustration"),
        Example("不是生气，只是有点心寒。", "sadness and restraint"),
        Example("我以为努力就能被理解。", "regret and disappointment"),
        Example("笑着说没关系，其实很难过。", "sadness and suppression"),
    ]

# 字符串标准化函数
def normalize(s: str) -> str:
    return (s or "").strip().lower()

# 准确率度量函数
def accuracy_metric(example: Example, pred: str) -> int:
    return int(normalize(example.label) == normalize(pred))

# 优化情绪分类模块
def optimize_sentiment(trainset: List[Example], valset: List[Example]) -> SentimentClassifier:
    # 指标函数用于 MIPROv2 优化
    def metric_fn(ex: Example, out_obj) -> float:
        return accuracy_metric(ex, getattr(out_obj, "sentiment", ""))
    # 初始化分类模块
    module = SentimentClassifier()
    # 初始化优化器
    optimizer = dspy.MIPROv2(metric=metric_fn, auto="medium")
    # 转换训练集
    train_ex = [dspy.Example(text=e.text, emotions="", intensity="", sentiment=e.label).with_inputs("text") for e in trainset]
    val_ex = [dspy.Example(text=e.text, emotions="", intensity="", sentiment=e.label).with_inputs("text") for e in valset]
    # 如果验证集为空，取训练集最后一个做验证
    if len(val_ex) == 0 and len(train_ex) > 1:
        val_ex.append(train_ex[-1])
        train_ex = train_ex[:-1]
    # 执行优化
    return optimizer.compile(module, trainset=train_ex, valset=val_ex, requires_permission_to_run=False)

# 评估分类模块
def evaluate(module: SentimentClassifier, dataset: List[Example]) -> float:
    scores = []
    for ex in dataset:
        # 调用模块获取预测
        out = module(text=ex.text, emotions="", intensity="")
        # 计算准确率
        scores.append(accuracy_metric(ex, getattr(out, "sentiment", "")))
    # 返回平均准确率
    return sum(scores)/max(len(dataset),1)

# 反馈文件路径
_FEEDBACK_FILE = "feedback_history.json"

# 加载已有反馈
def load_feedback() -> List[Example]:
    if os.path.exists(_FEEDBACK_FILE):
        try:
            with open(_FEEDBACK_FILE,"r",encoding="utf-8") as f:
                return [Example(**d) for d in json.load(f)]
        except:
            return []
    return []

# 保存反馈到文件
def save_feedback(data: List[Example]) -> None:
    with open(_FEEDBACK_FILE,"w",encoding="utf-8") as f:
        json.dump([e.__dict__ for e in data], f, ensure_ascii=False, indent=2)

# 主函数
def main():
    save_path = "optimized_sentiment_classifier"
    feedback_data: List[Example] = load_feedback()  # 读取历史反馈

    # 加载已有优化模块或新建
    if os.path.exists(save_path):
        print(f"[Load] existing sentiment module")
        sentiment_module = dspy.load(save_path)
        # 兼容类型不匹配
        if not isinstance(sentiment_module, SentimentClassifier):
            base = SentimentClassifier()
            if hasattr(sentiment_module,"predict"):
                base.predict = getattr(sentiment_module,"predict")
            sentiment_module = base
    else:
        data = small_dataset()
        trainset, valset = data[:3], data[3:]
        sentiment_module = optimize_sentiment(trainset,valset)
        sentiment_module.save(save_path,save_program=True)

    # 初始化分层管线系统
    system = HierarchicalSentimentSystem(sentiment_module=sentiment_module)
    print("Hierarchical sentiment system started. exit/quit/q to stop")

    while True:
        try:
            user_text = input("\n输入文本：").strip()  # 获取用户输入
        except (EOFError,KeyboardInterrupt):
            print("exit")
            break
        if user_text.lower() in ("exit","quit","q"):
            break

        # 调用管线获取所有模块输出
        result = system(user_text)
        print("→ sentiment:", result.get("sentiment","unknown"))
        if result.get("emotions",""):
            print("→ emotions:", result["emotions"])
        if result.get("intensity",""):
            print("→ intensity:", result["intensity"])
        if result.get("reasoning",""):
            print("→ reasoning:", result["reasoning"])

        # 收集用户反馈
        feedback = input("判断正确吗? y/n:").strip().lower()
        if feedback=="n":
            label = input("正确标签:").strip()
            if label:
                feedback_data.append(Example(user_text,label))
                save_feedback(feedback_data)  # 保存反馈

        # 每积累 N 条反馈执行一次优化
        N=2
        if len(feedback_data)>=N:
            print(f"[Re-Optimize] collected {len(feedback_data)} feedback samples")
            data_all = small_dataset()+feedback_data
            split=int(0.8*len(data_all))
            if split<1: split=1
            trainset,valset=data_all[:split],data_all[split:]
            if len(valset)==0 and len(trainset)>1:
                valset=[trainset[-1]]
                trainset=trainset[:-1]
            optimized=optimize_sentiment(trainset,valset)
            optimized.save(save_path,save_program=True)
            # 更新管线里的分类模块
            system.sentiment=optimized
            feedback_data=[]  # 清空临时反馈
            print("[Re-Optimize] module updated")

    print("MLflow run: mlflow ui --port 5000")

if __name__=="__main__":
    main()
