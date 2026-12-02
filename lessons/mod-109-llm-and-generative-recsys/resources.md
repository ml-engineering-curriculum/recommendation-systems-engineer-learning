# Resources for mod-109-llm-and-generative-recsys

Primary references the lecture chapters cite, plus the tooling and benchmarks you will reach for during the exercises. Links go to the primary source wherever possible.

## Generative recsys — core papers (chapters 01, 02)

- Rajput, Mehta, Singh, Keshavan, Vu, Heldt, Hong, Tay, Tran, Samost, Kula, Chi, Sathiamoorthy. *Recommender Systems with Generative Retrieval (TIGER).* NeurIPS 2023. [arXiv 2305.05065](https://arxiv.org/abs/2305.05065)
- Zhai, Liao, Liu, Wang, Li, Zheng, Wang, Li, Niu, He, Wu, Guo, Luk, Lin, Li, Yu, Ozkan, Chao, Yan, Kaplan, Ellis, Zhang, Guo, Kang, Xie, Zheng, Li, Wang, Yan, Zhao, Chen. *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU).* ICML 2024. [arXiv 2402.17152](https://arxiv.org/abs/2402.17152)
- Lee, Kim, Kim, Ko. *Autoregressive Image Generation using Residual Quantization (RQ-VAE).* CVPR 2022. [arXiv 2203.01941](https://arxiv.org/abs/2203.01941)

## Prompt-based LLM recsys (chapter 03)

- Geng, Liu, Fu, Ge, Zhang. *Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt & Predict Paradigm (P5).* RecSys 2022. [arXiv 2203.13366](https://arxiv.org/abs/2203.13366)
- Bao, Zhang, Zhang, Wang, Feng, He. *TallRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation.* RecSys 2023. [arXiv 2305.00447](https://arxiv.org/abs/2305.00447)
- Zhang, Wang, Hou, Ma, Wang, Zhao, Dong. *Recommendation as Instruction Following: A Large Language Model Empowered Recommendation Approach (InstructRec).* 2023. [arXiv 2305.07001](https://arxiv.org/abs/2305.07001)
- Fan, Zhao, Li, Liu, Mei, Wang, Wen, Tang, Tang, Li, Yin, Li. *Recommender Systems in the Era of Large Language Models (LLMs).* IEEE TKDE 2024. [arXiv 2307.02046](https://arxiv.org/abs/2307.02046)
- Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv 2106.09685](https://arxiv.org/abs/2106.09685)
- Rafailov, Sharma, Mitchell, Ermon, Manning, Finn. *Direct Preference Optimization (DPO).* NeurIPS 2023. [arXiv 2305.18290](https://arxiv.org/abs/2305.18290)
- Hoffmann et al. *Training Compute-Optimal Large Language Models (Chinchilla).* NeurIPS 2022. [arXiv 2203.15556](https://arxiv.org/abs/2203.15556)

## Sequential recsys baselines you will compare against (chapters 01–03, exercise 01, exercise 03)

- Kang & McAuley. *Self-Attentive Sequential Recommendation (SASRec).* ICDM 2018. [arXiv 1808.09781](https://arxiv.org/abs/1808.09781)
- Sun, Liu, Wu, Pei, Lin, Ou, Jiang. *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* CIKM 2019. [arXiv 1904.06690](https://arxiv.org/abs/1904.06690)
- Pancha, Wang, Ying, Ekici, Zhu, Yang, Rangadurai, Liang, Eksombatchai. *PinnerFormer: Sequence Modeling for User Representation at Pinterest.* KDD 2022. [arXiv 2205.04507](https://arxiv.org/abs/2205.04507)
- Cui, Liu, Jiang, He, Wang, Qin, Chen, Li, Dong, Dong, Zhang, Wang. *M6-Rec: Generative Pretrained Language Models are Open-Ended Recommender Systems.* 2022. [arXiv 2205.08084](https://arxiv.org/abs/2205.08084)

## Embedding-model families for fine-tuning (chapter 04, exercise 04)

- Reimers & Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019. [arXiv 1908.10084](https://arxiv.org/abs/1908.10084) · [Sentence-Transformers](https://www.sbert.net/)
- Wang, Yang, Huang, Yang, Majumder, Wei. *Text Embeddings by Weakly-Supervised Contrastive Pre-training (E5).* 2022. [arXiv 2212.03533](https://arxiv.org/abs/2212.03533) · [intfloat/e5 on HF](https://huggingface.co/intfloat)
- Xiao, Liu, Zhang, Muennighoff. *C-Pack: Packed Resources for General Chinese Embeddings (BGE family).* 2023. [arXiv 2309.07597](https://arxiv.org/abs/2309.07597) · [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding)
- Li, Zhang, Zhang, Long, Xie, Zhang. *Towards General Text Embeddings with Multi-stage Contrastive Learning (GTE).* 2023. [arXiv 2308.03281](https://arxiv.org/abs/2308.03281) · [Alibaba-NLP on HF](https://huggingface.co/Alibaba-NLP)
- Nussbaum, Morris, Duderstadt, Mulyar. *Nomic Embed: Training a Reproducible Long Context Text Embedder.* 2024. [arXiv 2402.01613](https://arxiv.org/abs/2402.01613) · [nomic-ai](https://github.com/nomic-ai/nomic)
- Muennighoff, Tazi, Magne, Reimers. *MTEB: Massive Text Embedding Benchmark.* EACL 2023. [arXiv 2210.07316](https://arxiv.org/abs/2210.07316) · [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard)

## Hybrid-pipeline and retrieval infrastructure (chapter 05)

- Yi, Yang, Hong, Cheng, Heldt, Kumthekar, Zhao, Wei, Chi. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys 2019. [DOI](https://dl.acm.org/doi/10.1145/3298689.3346996)
- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016. [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- Naumov et al. *Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM).* arXiv 2019. [arXiv 1906.00091](https://arxiv.org/abs/1906.00091) · [Reference impl](https://github.com/facebookresearch/dlrm)
- Wang et al. *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems.* WWW 2021. [arXiv 2008.13535](https://arxiv.org/abs/2008.13535)
- Johnson, Douze, Jégou. *Billion-scale similarity search with GPUs (FAISS).* [Repo](https://github.com/facebookresearch/faiss)
- Guo et al. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN).* ICML 2020. [arXiv 1908.10396](https://arxiv.org/abs/1908.10396)
- Malkov & Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs (HNSW).* IEEE TPAMI 2020. [arXiv 1603.09320](https://arxiv.org/abs/1603.09320)
- TorchRec. [Docs](https://pytorch.org/torchrec/)
- NVIDIA Merlin. [Site](https://developer.nvidia.com/merlin)

## Build-vs-adopt framing and evaluation hygiene (chapter 06)

- Krichene & Rendle. *On Sampled Metrics for Item Recommendation.* KDD 2020 Best Paper. [DOI](https://dl.acm.org/doi/10.1145/3394486.3403226)
- Dacrema, Cremonesi, Jannach. *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys 2019 Best Paper. [arXiv 1907.06902](https://arxiv.org/abs/1907.06902)

## Cross-track peer tracks (chapter 07)

- `nlp-engineer-learning` — deep NLP depth (peer, level 30).
- `fine-tuning-engineer-learning` — post-training depth (peer, level 30).
- `rag-engineer-learning` — dense-retrieval depth for Q&A (peer, level 25).
- `senior-agentic-ai-engineer-learning` — agent-driven and conversational commerce (peer, level 40).

## Datasets you will touch in the exercises

- Amazon Reviews 5-core (Beauty, Sports and Outdoors, Toys and Games, Books). [UCSD Jianmo Ni / Julian McAuley](https://nijianmo.github.io/amazon/index.html)
- MovieLens (1M, 10M, 25M). [GroupLens](https://grouplens.org/datasets/movielens/)
- Yelp Open Dataset. [Yelp](https://www.yelp.com/dataset)

## Ongoing reading cadence (feeds back into mod-101 chapter 06 and mod-113)

- ACM RecSys. [Conference site](https://dl.acm.org/conference/recsys)
- ACM SIGKDD. [Conference site](https://dl.acm.org/conference/kdd)
- NeurIPS, ICML, ICLR. Primary venues for the generative-recsys line (TIGER, HSTU appeared at NeurIPS and ICML respectively).
- Meta AI Research. [Site](https://ai.meta.com/research/)
- Google Research. [Site](https://research.google/blog/)
- Pinterest Engineering. [Site](https://medium.com/pinterest-engineering)
- Netflix Tech Blog. [Site](https://netflixtechblog.com/)
