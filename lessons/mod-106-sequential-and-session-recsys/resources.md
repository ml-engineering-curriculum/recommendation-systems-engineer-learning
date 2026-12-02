# Resources for mod-106-sequential-and-session-recsys

Primary references cited by the chapters. Links go to the original paper, dataset, library documentation, or engineering-blog source wherever possible.

## The sequential recsys contract and taxonomy (chapter 01)

- *This chapter is a framing / taxonomy document and composes references used in chapters 02 – 11.* It names the boundary to:
  - `nlp-engineer-learning` (peer track, level 30) for transformer-backbone depth.
  - mod-104 of this track (two-tower retrieval) for the retrieval user-tower contract.
  - mod-105 of this track (DLRM pattern-template) for the ranker's user-slice contract.
  - mod-109 of this track (generative recsys) for the sibling line.

## GRU4Rec — session RNNs and the sampled loss (chapter 02)

- Hidasi, Karatzoglou, Baltrunas, Tikk. *Session-based Recommendations with Recurrent Neural Networks.* ICLR 2016. [arXiv](https://arxiv.org/abs/1511.06939)
- Hidasi, Karatzoglou. *Recurrent Neural Networks with Top-k Gains for Session-based Recommendations.* CIKM 2018. [arXiv](https://arxiv.org/abs/1706.03847)
- Rendle, Freudenthaler, Gantner, Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009. [arXiv](https://arxiv.org/abs/1205.2618)
- GRU4Rec reference implementation (Theano / TensorFlow). [Repo](https://github.com/hidasib/GRU4Rec)
- RecSys 2015 Challenge (YOOCHOOSE) dataset. [Site](https://recsys.acm.org/recsys15/challenge/)
- Diginetica dataset (CIKM Cup 2016). [Site](https://competitions.codalab.org/competitions/11161)

## DIN — fixed-window attention over behaviours (chapter 03)

- Zhou, Zhu, Song, Fan, Zhu, Ma, Yan, Jin, Li, Gai. *Deep Interest Network for Click-Through Rate Prediction.* KDD 2018. [arXiv](https://arxiv.org/abs/1706.06978)
- Alibaba DIN reference implementation. [Repo](https://github.com/zhougr1993/DeepInterestNetwork)
- Amazon Reviews (McAuley lab, 2014 / 2018 release). [Site](https://jmcauley.ucsd.edu/data/amazon/) (older releases) · [2018 release](http://deepyeti.ucsd.edu/jianmo/amazon/index.html)

## DIEN — interest evolution with GRU and auxiliary loss (chapter 04)

- Zhou, Mou, Fan, Pi, Bian, Zhou, Zhu, Gai. *Deep Interest Evolution Network for Click-Through Rate Prediction.* AAAI 2019. [arXiv](https://arxiv.org/abs/1809.03672)
- Alibaba DIEN reference implementation. [Repo](https://github.com/mouna99/dien)

## SASRec — causal self-attention and sampled softmax (chapter 05)

- Kang, McAuley. *Self-Attentive Sequential Recommendation.* ICDM 2018. [arXiv](https://arxiv.org/abs/1808.09781)
- Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. *Attention Is All You Need.* NeurIPS 2017. [arXiv](https://arxiv.org/abs/1706.03762)
- SASRec reference implementation. [Repo](https://github.com/kang205/SASRec)
- SASRec PyTorch port (common). [Repo](https://github.com/pmixer/SASRec.pytorch)

## BERT4Rec — bidirectional MLM pretraining (chapter 06)

- Sun, Liu, Wu, Pei, Lin, Ou, Jiang. *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* CIKM 2019. [arXiv](https://arxiv.org/abs/1904.06690)
- Devlin, Chang, Lee, Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019. [arXiv](https://arxiv.org/abs/1810.04805)
- Petrov, Macdonald. *A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation.* RecSys 2022. [arXiv](https://arxiv.org/abs/2207.07483)
- BERT4Rec reference implementation. [Repo](https://github.com/FeiSun/BERT4Rec)

## S³-Rec — self-supervised pretext objectives (chapter 07)

- Zhou, Wang, Zhao, Wang, Du, Wen, Zhao, Wen. *S³-Rec: Self-Supervised Learning for Sequential Recommendation with Mutual Information Maximization.* CIKM 2020. [arXiv](https://arxiv.org/abs/2008.07873)
- Xie, Sun, Liu, Gao, Ding, Cui, Rong, Huang, Kuo. *Contrastive Learning for Sequential Recommendation (CL4SRec).* ICDE 2022. [arXiv](https://arxiv.org/abs/2010.14395)
- Chen, Liu, Li, Zhou, Pan, Yang, Xu, King, Yu. *Intent Contrastive Learning for Sequential Recommendation (ICLRec).* WWW 2022. [arXiv](https://arxiv.org/abs/2202.02519)
- Qiu, Huang, Li, Wang, Li. *Contrastive Learning for Representation Degeneration Problem in Sequential Recommendation (DuoRec).* WSDM 2022. [arXiv](https://arxiv.org/abs/2110.05730)
- S³-Rec reference implementation. [Repo](https://github.com/RUCAIBox/CIKM2020-S3Rec)
- Oord, Li, Vinyals. *Representation Learning with Contrastive Predictive Coding (InfoNCE).* arXiv 2018. [arXiv](https://arxiv.org/abs/1807.03748)

## Long-sequence modelling at scale (chapter 08)

- Pancha, Pal, Wang, Kemeny, Chen, Eksombatchai. *PinnerFormer: Sequence Modeling for User Representation at Pinterest.* KDD 2022. [arXiv](https://arxiv.org/abs/2205.04507)
- Pi, Zhou, Zhang, Wang, Ren, Fan, Li, Gai. *Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction (SIM).* CIKM 2020. [arXiv](https://arxiv.org/abs/2006.05639)
- Chen, Pi, Xu, Ren, Zhang, Zhang, Fan, Yu, Gai. *End-to-End User Behavior Retrieval in Click-Through Rate Prediction Model (ETA).* arXiv 2021. [arXiv](https://arxiv.org/abs/2108.04468)
- Li, Liu, Xu, Wang, Wang, Ding, Liu. *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (MIND).* CIKM 2019. [arXiv](https://arxiv.org/abs/1904.08030)
- Cen, Zhang, Zou, Zhou, Yang, Tang. *Controllable Multi-Interest Framework for Recommendation (ComiRec).* KDD 2020. [arXiv](https://arxiv.org/abs/2005.09347)
- Lv, Jin, Yu, Sun, Lin, Yang, Zhang. *SDM: Sequential Deep Matching Model for Online Large-scale Recommender System.* CIKM 2019. [arXiv](https://arxiv.org/abs/1909.00385)
- Choromanski, Likhosherstov, Dohan, Song, et al. *Rethinking Attention with Performers.* ICLR 2021. [arXiv](https://arxiv.org/abs/2009.14794)
- Wang, Li, Khabsa, Fang, Ma. *Linformer: Self-Attention with Linear Complexity.* arXiv 2020. [arXiv](https://arxiv.org/abs/2006.04768)
- Dao, Fu, Ermon, Rudra, Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022. [arXiv](https://arxiv.org/abs/2205.14135)
- Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* 2023. [arXiv](https://arxiv.org/abs/2307.08691)
- Katharopoulos, Vyas, Pappas, Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* ICML 2020. [arXiv](https://arxiv.org/abs/2006.16236)
- Amazon Reviews 2023 release (McAuley lab). [Site](https://amazon-reviews-2023.github.io/)
- Hou, Mu, Zhao, Lu, Wu, McAuley. *Bridging Language and Items for Retrieval and Recommendation.* arXiv 2024 (Amazon Reviews 2023 benchmark paper). [arXiv](https://arxiv.org/abs/2403.03952) <!-- needs-research: confirm this is the current canonical Amazon Reviews 2023 benchmark paper or swap with the one the McAuley lab cites on the dataset site when a reviewer wants precision. -->
- Pinterest Engineering. *PinnerFormer: Modeling Users for Pinterest.* (blog accompanying the paper.) [Blog](https://medium.com/pinterest-engineering/pinnerformer-modeling-users-for-pinterest-99cd4a41d7bb)

## Embedding rotation, reset, and vocabulary churn (chapter 09)

- Liu, Rangadurai, He, Malreddy, Gao, Liu, Chen, Lakshminarayanan, Mhaskar, Guo, Alam, Nagaraju, Pandey. *Monolith: Real Time Recommendation System With Collisionless Embedding Table.* arXiv 2022 / DLRS 2022. [arXiv](https://arxiv.org/abs/2209.07663)
- *This chapter is partly an operational-practices document and composes mod-105 chapter 09 (TorchRec sharding) and chapter 10 (Monolith collisionless) with mod-103 chapter 07 (training-serving parity).* See those modules' resources.md for the storage-layer references.
- TorchRec. [Repo](https://github.com/pytorch/torchrec) · [Docs](https://pytorch.org/torchrec/)

## Authoring the sequential-modelling standard (chapter 10)

- *This chapter is a policy / decision document and does not add primary research citations.* It composes chapters 02 – 09 and refers out to:
  - mod-104 chapter 02 (two-tower retrieval contract).
  - mod-105 chapter 01 (DLRM pattern-template).
  - mod-109 for the generative-recsys boundary (specific references below).

## Boundaries — `nlp-engineer-learning` and mod-109 (chapter 11)

- Vaswani et al., 2017 (above) — the transformer-backbone reference `nlp-engineer-learning` owns.
- Dao, 2022 / 2023 (above) — FlashAttention variants, `nlp-engineer-learning` territory.
- Rajput, Mehta, Singh, Keshavan, Vu, Heldt, Hong, Tay, Tran, Samost, Kula, Chi, Sathiamoorthy. *Recommender Systems with Generative Retrieval (TIGER).* NeurIPS 2023. [arXiv](https://arxiv.org/abs/2305.05065)
- Zhai, Liao, Liu, Wang, Li, Liu, Gao, Xue, Lam, Wang, Shah, Bu, Nagarkatti, Lu, Luo, Natesan, Yue, Huang, Yan, Rao, Mittal, Ananthakrishnan, Keerthi, Zhai, Xie, Sridharan, Yu, Li, Puvvada, Eisenschlos, Cheng, Chen, Mohan. *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU).* ICML 2024. [arXiv](https://arxiv.org/abs/2402.17152)

## Datasets

- MovieLens-1M, -25M. [Site](https://grouplens.org/datasets/movielens/)
- Amazon Reviews (McAuley lab, legacy releases). [Site](https://jmcauley.ucsd.edu/data/amazon/)
- Amazon Reviews 2023. [Site](https://amazon-reviews-2023.github.io/)
- YOOCHOOSE (RecSys 2015 Challenge). [Site](https://recsys.acm.org/recsys15/challenge/)
- Diginetica (CIKM Cup 2016). [Site](https://competitions.codalab.org/competitions/11161)
- Taobao `user_behavior`. [Site](https://tianchi.aliyun.com/dataset/) <!-- needs-research: link the exact Tianchi dataset id for the Taobao user-behavior benchmark once a reviewer wants a deep-link. -->
- KuaiRand (Kuaishou multi-task). [Site](https://kuairand.com/)
- Last.fm 1K-user listening dataset. [Site](https://millionsongdataset.com/lastfm/)

## Industry engineering posts (context)

- Pinterest Engineering. *Blog.* [Medium](https://medium.com/pinterest-engineering)
- Alibaba Tech / Tianchi. *DIN / DIEN / SIM / ETA case studies.* [Alibaba Tech](https://alibabatech.medium.com/)
- Meta Engineering. *DLRM, TorchRec; HSTU accompanying posts.* [Blog](https://engineering.fb.com/)
- Google Research. *Recommender blog posts across YouTube / search / Play.* [Blog](https://research.google/blog/)
- Netflix Technology Blog. [Medium](https://netflixtechblog.com/)
- Spotify Engineering. [Blog](https://engineering.atspotify.com/)
- ByteDance / TikTok — the Monolith paper above is the primary public record of TikTok's training infra; separate production sequential-ranker references appear across RecSys, KDD, WWW.

## Replication and open-source libraries

- RecBole. *A unified benchmark library for recsys — includes SASRec, BERT4Rec, GRU4Rec, S³-Rec, DIN implementations.* [Repo](https://github.com/RUCAIBox/RecBole) · [Docs](https://recbole.io/)
- Transformers4Rec (NVIDIA). *Sequential + session recsys built on Hugging Face transformers.* [Repo](https://github.com/NVIDIA-Merlin/Transformers4Rec) · [Docs](https://nvidia-merlin.github.io/Transformers4Rec/)
- Microsoft Recommenders. [Repo](https://github.com/microsoft/recommenders)
