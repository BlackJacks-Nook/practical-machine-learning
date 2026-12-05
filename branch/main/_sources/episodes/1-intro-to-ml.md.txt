# Introduction to Machine Learning


Nowadays, you might hear people talking about buzzwords such as Artificial Intelligence (AI), Large Language Models (LLMs), Deep Learning (DL), and Machine Learning (ML), etc. But what do these terms actually mean? Are they describing the same thing, or are there differences between them? How are they connected, and what is the relationship between them?


In this episode, we will explore what machine learning is and why it has become so popular in recent years. We will clarify the relationships between AI, ML, DL, and LLMs, and discuss how machine learning fits into the broader picture of AI. We will also take a look at the history of AI, including its three major waves of growth and two AI winters, before concluding with representative applications of machine learning across different domains.


:::{objectives}
- Provide a general overview of ML and why we need ML.
- Trace historical evolution from AI to ML and DL.
- Explain relationship between AI, ML, DL.
- Explore why should use ML and list representative real-world applications of ML.
:::


:::{instructor-note}
- 15 min teaching
- 5 min exercises/discussion
:::


## 1. What is ML and Why ML?


ML is a field of computer science that studies algorithms and techniques enabling computers to learn patterns from data and make predictions or decisions **without being explicitly programmed**, thereby automating solutions to complex problems that are difficult to solve using conventional programming methods.
- In **conventional programming**, programmer explicitly codes logic (rules) to transform inputs (data) into outputs (answers), making it suitable for well-defined, rule-based tasks.
- In **machine learning**, system learns logic (rules) from data and answers, making it ideal for complex, pattern-based tasks where explicit rules are hard to define.
- Choice between them depends on problem, data availability, and complexity.


:::{figure} ../images/fundamentals/classic-programming-vs-ml.jpg
:align: center
:width: 80%

*Figure: [Classic programming *vs.* machine learning](https://twimlai.com/resources/kubernetes-for-mlops/)*
:::


Why should we use ML, and why should we care about AI? In today's world, we generate enormous amounts of data through scientific experiments, industrial processes, digital services, and everyday activities.
However, collecting data is only the first step; the real value lies in our ability to **extract useful information and knowledge from data**.
Traditional programming approaches rely on explicitly defined rules and instructions, which can be difficult to develop when dealing with complex problems or large and diverse datasets.
Machine learning offers a different approach: **instead of programming every rule, we allow computers to learn patterns and relationships from data, enabling them to make predictions, identify trends, and support decision-making**.
This makes ML a powerful tool for solving problems that would otherwise be difficult, time-consuming, or even impossible to address using conventional approaches.


More broadly, AI is changing the way we conduct research, develop technologies, and interact with the world.
It is creating new opportunities across many domains, from accelerating scientific discovery and improving healthcare to optimizing industrial processes and enabling more intelligent services.
At the same time, AI is not a magic solution to every problem.
Its results depend on the quality of data, the methods being used, and how carefully the systems are designed and evaluated.
Understanding AI and ML is therefore important not only for those who develop these technologies but also for those who use them.
By understanding their capabilities, limitations, and potential risks, we can make better decisions about when and how to use them effectively and responsibly.


## 2. Relation with AI and DL, and LLM


:::{figure} ../images/fundamentals/relationship-ai-ml-dl.png
:align: center
:width: 50%

*Figure: [Relationship between AI, ML,and DL](https://carpentries-lab.github.io/deep-learning-intro/)*
:::

AI is broadest field, encompassing any technique that enables computers to mimic human intelligence, such as reasoning, problem-solving, perception, and decision-making.
AI includes a wide range of approaches, from rule-based systems (like expert systems) to modern data-driven methods.
It aims to create systems that can perform tasks that typically require human intelligence, such as playing chess, recognizing images, or understanding language.


ML is a subset of AI that focuses on algorithms and models that learn patterns from data to make predictions or decisions **without being explicitly programmed**.
ML is one of primary ways to achieve AI. It enables systems to improve performance over time by learning from experience (data) rather than relying solely on hardcoded rules.
ML includes various techniques like supervised learning (*e.g.*, regression, classification), unsupervised learning (*e.g.*, clustering, dimensionality reduction), and reinforcement learning.


DL is a specialized subset of ML, and it leverages artificial neural networks (NNs) inspired by human brain to tackle tasks like image recognition, speech processing, and natural language understanding. DL excels in handling unstructured data (*e.g.*, images, audio, text) and requires significant computational power and large datasets for training.


LLMs are a type of AI model designed to understand and generate human language. They are built using DL techniques, typically based on a NN architecture called the **Transformer**, and are trained on vast amounts of text data to learn patterns, relationships, and structures in language.
Through this training, LLMs can perform a wide range of language-related tasks, such as answering questions, summarizing documents, translating languages, writing code, and generating text.


:::{callout} AI-ML-DL-LLM
:class: dropdown

LLMs are part of the broader AI landscape.
- AI is the overarching field, machine learning (ML) is an approach that enables machines to learn from data, deep learning (DL) is a subset of ML based on multi-layer neural networks.
- LLMs are a particular application of deep learning focused on language. Popular examples include GPT, Claude, and Gemini.
	- Traditional LLM refers to models trained primarily on text to understand and generate human language.
	- However, modern AI models are increasingly moving beyond text and can process multiple types of data, including images, audio, and video.
		- These are often called **multimodal models**.
		- They can combine different modalities, for example, understanding an image together with a text question, processing spoken language, or analyzing video.
		- Some multimodal models can also generate images, speech, or other forms of content.
:::


## 3. ML in a Bigger Picture


The history of AI is often described as a sequence of **three major booms**, separated by two periods known as **AI winters**. These periods reflect how expectations, technological capabilities, research progress, and available funding have evolved over time.
Looking at this history helps us understand that today's AI revolution did not happen overnight; it is the result of decades of research, successes, failures, and technological breakthroughs.


:::{figure} ../images/fundamentals/three-booms-two-winters-of-ai.jpg
:align: center
:width: 95%
:::


### 3.1 The beginning of AI (1940s–1950s)


The foundations of AI can be traced back to the 1940s and 1950s, when researchers began exploring whether machines could simulate human intelligence.
In 1943, Warren McCulloch and Walter Pitts proposed a mathematical model of artificial neurons, providing an early foundation for neural networks.
In 1950, Alan Turing published his famous paper Computing Machinery and Intelligence, introducing the question of whether machines can think and proposing what later became known as the Turing Test.
In 1956, the Dartmouth Conference formally introduced the term Artificial Intelligence and is widely regarded as the birth of AI as a research field.

**Early research focused on symbolic reasoning, mathematical logic, and problem-solving**. Representative ideas and methods:
- Artificial neuron models (McCulloch–Pitts, 1943)
- Turing Test (1950)
- Symbolic reasoning and mathematical logic
- Early neural networks and the Perceptron (1957)


### 3.2 First AI boom (1950s–1970s)


The first AI boom began in the late 1950s and continued through the 1960s and early 1970s. **Researchers were optimistic that computers could reproduce many aspects of human intelligence**.
Significant progress was made in symbolic AI, where knowledge was represented using symbols, logical rules, and explicit instructions.
Programs such as Logic Theorist and General Problem Solver demonstrated that computers could solve mathematical and logical problems.
Search algorithms, automated theorem proving, and early natural language processing also attracted considerable attention.


However, **many of these systems worked well only in simplified environments and struggled with real-world complexity**. Representative algorithms and methods:
- Symbolic AI and rule-based reasoning
- Search algorithms (BFS, DFS, heuristic search)
- Automated theorem proving
- Logic Theorist and General Problem Solver
- Early natural language processing
- Perceptron and early neural networks


### 3.3 First AI winter (1970s–early 1980s)


Despite the initial enthusiasm, progress in AI did not meet the high expectations. Early systems faced significant limitations in computational power, memory, and the ability to handle complex real-world problems.
Symbolic approaches struggled with combinatorial complexity and the difficulty of representing common-sense knowledge.
Meanwhile, the limitations of single-layer perceptrons were highlighted in the book Perceptrons (1969) by Marvin Minsky and Seymour Papert.
These challenges, together with disappointing results, led to reduced research funding and declining interest in AI. This period became known as the first AI winter.

Key challenges:
- Limited computing power and memory
- Combinatorial explosion in search and reasoning
- Difficulty representing common-sense knowledge
- Limitations of single-layer neural networks
- Reduced government funding and research investment


### 3.4 Second AI boom (1980s)


AI experienced a second boom during the 1980s, largely **driven by the success and commercial adoption of expert systems**.
Unlike earlier general-purpose approaches, expert systems focused on specific domains by encoding the knowledge and decision-making rules of human experts. They were applied in areas such as medicine, engineering, and industrial diagnosis.

At the same time, neural network research regained momentum. The backpropagation algorithm became widely recognized as an effective method for training multilayer neural networks, helping revive interest in connectionist approaches. Other developments, including Hopfield networks and Bayesian methods, also contributed to the growth of AI research.

Representative algorithms and methods:
- Expert systems and knowledge-based systems
- Rule-based inference engines
- Backpropagation for training neural networks
- Multilayer perceptrons (MLPs)
- Hopfield networks (2024 Nobel Prize in Physics)
- Bayesian networks


### 3.5 Second AI winter (late 1980s–1990s)


The second AI winter followed when the limitations of expert systems became increasingly apparent. Although these systems performed well in narrow and controlled environments, they were expensive to develop and maintain, difficult to scale, and unable to adapt easily to new situations. Maintaining large collections of manually encoded rules became a major challenge.
The commercial market for specialized AI hardware, such as Lisp machines, also declined. As a result, investment and enthusiasm decreased again.
Nevertheless, AI research continued during this period, with important progress in statistical machine learning, probabilistic models, and data-driven approaches that would later become central to modern AI.

Representative methods and developments:
- Decision trees
- Support Vector Machines (SVMs)
- Bayesian networks and probabilistic reasoning
- Hidden Markov Models (HMMs)
- Reinforcement learning
- Statistical machine learning


### 3.6 Third AI boom (2010s–present)


The third AI boom began in the 2010s and continues today. Unlike previous waves, **this resurgence was driven by the combination of large datasets, powerful GPUs, improved algorithms, and increased computing resources**.
A major milestone was AlexNet's success in the 2012 ImageNet competition, demonstrating the power of deep convolutional neural networks for image recognition. Since then, deep learning has achieved remarkable results in computer vision, speech recognition, natural language processing, and many other fields. The introduction of the Transformer architecture in 2017 further accelerated progress in language modelling, leading to the development of LLMs and generative AI systems. More recently, multimodal models have expanded AI capabilities beyond text to images, audio, and video.


Representative algorithms and methods:
- Deep Neural Networks (DNNs)
- Convolutional Neural Networks (CNNs)
- Recurrent Neural Networks (RNNs) and LSTMs
- Generative Adversarial Networks (GANs)
- Reinforcement Learning and Deep Reinforcement Learning
- Transformer architecture and attention mechanisms
- Large Language Models (LLMs), e.g. GPT and BERT
- Diffusion models for image and video generation
- Multimodal AI models (text, image, audio, and video)


:::{warning}

The three AI booms illustrate an important lesson: **AI progress is not a continuous upward trajectory**. Each boom was driven by new ideas and technological advances, while each winter reflected the gap between expectations and what the technology could actually deliver at the time.
:::


### 3.7 Is another AI winter coming?


Given the history of AI, with three major waves of enthusiasm and two AI winters, an important question arises: are we heading toward another AI bubble, or even a third AI winter? Today, AI is attracting enormous investment, and expectations around generative AI, large language models, and autonomous AI agents are growing rapidly. However, despite impressive achievements, challenges remain, including high computational costs, energy consumption, data limitations, reliability issues, and uncertainty about the long-term economic returns of AI investments. Some people believe that expectations are growing faster than the technology's actual capabilities and practical value, raising concerns about a potential AI bubble.

On the other hand, today's AI landscape is fundamentally different from previous AI booms. AI technologies are already being widely adopted in scientific research, industry, healthcare, education, and everyday applications. Rather than simply asking whether another AI winter is coming, we should consider how AI will evolve, which applications will deliver sustainable value, and what limitations still need to be overcome. Whether we are experiencing an AI bubble or the beginning of a lasting technological transformation remains an open question. One lesson from history is clear: technological progress does not always follow the expectations or hype surrounding it.


:::{callout} Take-home messages: A brief history of AI
:class: dropdown

- **AI is not new**: The field has been around since the 1950s, with decades of research behind today's breakthroughs.
- **Progress comes in waves**: AI development has experienced three major booms and two AI winters, reflecting changing expectations, capabilities, and investment.
- **No single breakthrough made AI possible**: Progress has relied on advances in algorithms, computing power, data availability, and hardware.
- **Different approaches have shaped AI**: From symbolic reasoning and expert systems to statistical machine learning, deep learning, and generative AI.
- **Today's AI boom is built on the past**: Modern technologies such as LLMs and multimodal models are the result of decades of accumulated research and technological advances.
- **Hype and reality are not always the same**: AI has enormous potential, but understanding its limitations and focusing on real-world value is essential.

AI从20世纪中叶至今经历了**三次高潮(起)和两次低谷(落)**
- **第一次起(1956年-1970年左右)**
	- 背景：1956年达特茅斯会议被认为是AI正式诞生
		- 那时研究者提出"让机器像人一样思考"的愿景
	- 代表进展：符号主义(Symbolic AI)、逻辑推理、简单搜索算法（如井字棋、积木世界）
	- 原因：计算机刚出现，人们对其潜力抱有极大期待，初期的小规模演示让大家误以为"通用智能"指日可待
- **第一次落(1970年代中后期)**
	- 原因
	- 算力不足：硬件能力远远达不到复杂推理的需求
	- 算法局限：符号主义方法只能处理玩具问题，无法扩展到现实世界
	- 资金削减：美国和英国政府减少了对AI资助(英国"莱特希尔报告"影响很大)
- **第二次起(1980年代中期-1990年代初)**
	- 背景：专家系统(Expert Systems)兴起，基于规则的知识库开始在工业和医学中应用
	- 代表进展：XCON系统(帮助配置计算机系统)、逻辑推理在企业中获得实际收益
	- 原因：商业应用推动，大量投资涌入，AI被认为终于要走向实用
- **第二次落(1990年代中后期)**
	- 原因：
	- 知识获取瓶颈：专家系统需要人工输入海量规则，难以维护和扩展
	- 系统脆弱：只在特定场景下有效，无法适应变化
	- 过度宣传：炒作过高预期，实际效果不佳，导致`第二次AI寒冬`
- **第三次起(2006年至今)**
	- 背景：深度学习崛起，结合大数据和GPU算力带来突破
	- 代表进展：
		- 2006年Hinton提出深度置信网络(DBN)
		- 2012年AlexNet在ImageNet大赛上击败传统方法
		- 之后语音识别、图像识别、自然语言处理全面爆发
	- 原因：
		- 算力飞跃(GPU、TPU)
		- 大数据驱动
		- 算法改进(深度神经网络、反向传播优化)
		- 产业推动(互联网巨头+开源框架)
- **总结**
	- 第一次落：符号主义方法 + 算力不足
	- 第二次落：专家系统的知识获取瓶颈 + 脆弱性 + 过度炒作
	- 第三次起：数据、算力、算法三要素齐备，推动深度学习爆发
:::


## 4. ML Applications


ML is used across a wide range of industries and real-world problems in healthcare, finance, CV, NLP, transportation, manufacturing industry, retail, and cybersecurity. Below are key categories of problems that can be applied using ML/DL.


| Application area | Example use Cases |
| :--------------: | :---------------: |
| Healthcare | Disease prediction & diagnosis, <br>medical image analysis, drug discovery |
| Finance | Fraud detection, credit scoring, algorithmic trading
| Retail & e-commerce | Product recommendations, customer segmentation, <br>demand forecasting |
| Transportation & autonomous systems | Self-driving cars, traffic prediction, route optimization |
| Natural language processing (NLP) | Chatbots and virtual assistants, sentiment analysis, <br>language translation |
| Manufacturing & industry | Predictive maintenance, quality control, <br>supply chain optimization |
| Computer Vision | Facial recognition, object detection, image classification |


:::{keypoints}
- Machine learning focuses on building systems that can learn patterns from data **without being explicitly programmed**.
- The relationship between artificial intelligence, machine learning, and deep learning.
- The importance of machine learning in daily work and lives.
- Three booms and two winters of AI.
- Representative AI applications.
:::

