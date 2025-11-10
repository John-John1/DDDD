# emotion-classification

#### 介绍
本项目通过优化提示词生成模块来达到让模型更好理解复杂情绪类别的目的(--MLflow写模块思考过程的记录)
在传统做法里，要让一个大语言模型准确识别特定方向的复杂情绪（比如“表面平静但内心委屈”）
 通常需要对模型的神经网络进行微调（fine-tuning）。
 但这种方法有两个显著缺点：
  1. 代价高、周期长；
  2.模型一旦更换，之前的微调结果就全部作废。
而使用 DSPy 的内置优化器（如 MIPROv2），情况完全不同。
 它不是去修改模型的权重，而是通过提示词的优化，
 在你的示例数据中自动搜索、组合、生成最能捕捉“特定情绪特征”的提示模板。
优化完成后，你得到的是一个经过 DSPy 自动调整的模块化提示程序（optimized module），
 可以直接作用于任何兼容的 LLM —— 不论是 DeepSeek、GPT 还是 Claude。
因此，只要你给 DSPy 明确的“复杂情绪样本”，
 它就能为你训练出一个提示词生成模块
 让任意大模型都具备识别这一类情绪的能力，
 而无需重新微调网络、也不依赖具体模型权重。

#### 软件架构
软件架构说明


#### 安装教程

1.  xxxx
2.  xxxx
3.  xxxx

#### 使用说明

1.  xxxx
2.  xxxx
3.  xxxx

#### 参与贡献

1.  Fork 本仓库
2.  新建 Feat_xxx 分支
3.  提交代码
4.  新建 Pull Request


#### 特技

1.  使用 Readme\_XXX.md 来支持不同的语言，例如 Readme\_en.md, Readme\_zh.md
2.  Gitee 官方博客 [blog.gitee.com](https://blog.gitee.com)
3.  你可以 [https://gitee.com/explore](https://gitee.com/explore) 这个地址来了解 Gitee 上的优秀开源项目
4.  [GVP](https://gitee.com/gvp) 全称是 Gitee 最有价值开源项目，是综合评定出的优秀开源项目
5.  Gitee 官方提供的使用手册 [https://gitee.com/help](https://gitee.com/help)
6.  Gitee 封面人物是一档用来展示 Gitee 会员风采的栏目 [https://gitee.com/gitee-stars/](https://gitee.com/gitee-stars/)
