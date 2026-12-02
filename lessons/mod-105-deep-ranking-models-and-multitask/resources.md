# Resources for mod-105-deep-ranking-models-and-multitask

Primary references cited by the chapters. Links go to the original paper, book, tool documentation, or engineering-blog source wherever possible.

## The ranking stage and the DLRM pattern-template (chapter 01)

- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016. [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- Naumov, Mudigere, Shi, Huang, Sundaraman, Park, Wang, Gupta, Wu, Azzolini, Dzhulgakov, Mallevich, Cherniavskii, Lu, Krishnamoorthi, Yu, Kondratenko, Pereira, Chen, Chen, Rao, Jia, Xiong, Smelyanskiy. *Deep Learning Recommendation Model for Personalization and Recommendation Systems.* arXiv:1906.00091, 2019. [arXiv](https://arxiv.org/abs/1906.00091)

## DLRM — architecture, Criteo, MLPerf (chapter 02)

- Naumov et al. *DLRM.* arXiv:1906.00091, 2019 (above).
- MLPerf Training Benchmarks — MLCommons. [Site](https://mlcommons.org/en/training-normal-32/) · [DLRM-dcnv2 reference](https://github.com/mlcommons/training/tree/master/recommendation_v2)
- TorchRec. *PyTorch recommender library.* [Repo](https://github.com/pytorch/torchrec) · [Docs](https://pytorch.org/torchrec/)
- FBGEMM-GPU. *Fused CUDA kernels for embedding operations.* [Repo](https://github.com/pytorch/FBGEMM) · [Docs](https://pytorch.org/FBGEMM/)
- Criteo Labs. *Criteo 1TB Click Logs Dataset.* [Site](https://ailab.criteo.com/ressources/) · [Kaggle Display Advertising Challenge](https://www.kaggle.com/c/criteo-display-ad-challenge)
- DLRM reference implementation. *facebookresearch/dlrm.* [Repo](https://github.com/facebookresearch/dlrm)

## Wide & Deep (chapter 03)

- Cheng, Koc, Harmsen, Shaked, Chandra, Aradhye, Anderson, Corrado, Chai, Ispir, Anil, Haque, Hong, Jain, Liu, Shah. *Wide & Deep Learning for Recommender Systems.* DLRS 2016. [arXiv](https://arxiv.org/abs/1606.07792)
- McMahan, Holt, Sculley, Young, Ebner, Grady, Nie, Phillips, Davydov, Golovin, Chikkerur, Liu, Wattenberg, Hrafnkelsson, Boulos, Kubica. *Ad Click Prediction: A View from the Trenches.* KDD 2013 (FTRL). [DOI](https://doi.org/10.1145/2487575.2488200) · [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/41159.pdf)
- Google AI Blog. *Wide & Deep Learning: Better Together with TensorFlow.* [Blog](https://ai.googleblog.com/2016/06/wide-deep-learning-better-together-with.html)

## DeepFM and xDeepFM (chapter 04)

- Guo, Tang, Ye, Li, He. *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction.* IJCAI 2017. [arXiv](https://arxiv.org/abs/1703.04247)
- Lian, Zhou, Zhang, Chen, Xie, Sun. *xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems.* KDD 2018. [arXiv](https://arxiv.org/abs/1803.05170)
- Rendle. *Factorization Machines.* ICDM 2010. [PDF](https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf) · [DOI](https://doi.org/10.1109/ICDM.2010.127)
- Juan, Zhuang, Chin, Lin. *Field-aware Factorization Machines for CTR Prediction.* RecSys 2016. [PDF](https://www.csie.ntu.edu.tw/~cjlin/papers/ffm.pdf)
- Song, Shi, Xiao, Duan, Xu, Zhang, Tang. *AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks.* CIKM 2019. [arXiv](https://arxiv.org/abs/1810.11921)
- DeepCTR. *A library of deep CTR models in Python.* [Repo](https://github.com/shenweichen/DeepCTR)
- FuxiCTR. *FuxiCTR benchmark and library.* [Repo](https://github.com/xue-pai/FuxiCTR)

## DCN v2 and the explicit/implicit trade-off (chapter 05)

- Wang, Shivanna, Cheng, Jain, Hong, Chi. *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems.* WWW 2021. [arXiv](https://arxiv.org/abs/2008.13535)
- Wang, Fu, Fu, Wang. *Deep & Cross Network for Ad Click Predictions.* ADKDD 2017. [arXiv](https://arxiv.org/abs/1708.05123)
- MLPerf DLRM-dcnv2 reference. [Repo](https://github.com/mlcommons/training/tree/master/recommendation_v2)

## Multi-task — shared bottom, MMoE, negative transfer (chapter 06)

- Ma, Zhao, Yi, Chen, Hong, Chi. *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE).* KDD 2018. [DOI](https://doi.org/10.1145/3219819.3220007) · [PDF](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/)
- Caruana. *Multitask Learning.* Machine Learning 1997. [DOI](https://doi.org/10.1023/A:1007379606734)
- Jacobs, Jordan, Nowlan, Hinton. *Adaptive Mixtures of Local Experts.* Neural Computation 1991. [DOI](https://doi.org/10.1162/neco.1991.3.1.79)
- Kendall, Gal, Cipolla. *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics.* CVPR 2018. [arXiv](https://arxiv.org/abs/1705.07115)
- Chen, Badrinarayanan, Lee, Rabinovich. *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks.* ICML 2018. [arXiv](https://arxiv.org/abs/1711.02257)

## PLE (chapter 07)

- Tang, Liu, Zhao, Zeng, Lin, Jiang. *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations.* RecSys 2020 (**Best Paper**). [DOI](https://doi.org/10.1145/3383313.3412236) · [PDF](https://dl.acm.org/doi/pdf/10.1145/3383313.3412236)

## ESMM — entire-space multi-task (chapter 08)

- Ma, Zhao, Hao, Guo, Xu, Gai. *Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate (ESMM).* SIGIR 2018. [arXiv](https://arxiv.org/abs/1804.07931)
- Wen, Zhang, Fang, Chen, Gao, Zhang, Xu, Du. *Entire Space Multi-Task Modeling via Post-Click Behavior Decomposition for Conversion Rate Prediction (ESMM²).* SIGIR 2020. [arXiv](https://arxiv.org/abs/1910.07099)
- Chapelle. *Modeling Delayed Feedback in Display Advertising.* KDD 2014. [PDF](http://olivier.chapelle.cc/pub/delayedConv.pdf)
- AliCCP (Ali-CCP) Dataset. *Taobao display + conversion dataset.* [Dataset](https://tianchi.aliyun.com/dataset/408)

## Embedding tables at scale — TorchRec sharding and FBGEMM (chapter 09)

- TorchRec. [Repo](https://github.com/pytorch/torchrec) · [Docs](https://pytorch.org/torchrec/)
- FBGEMM-GPU. [Repo](https://github.com/pytorch/FBGEMM)
- Meta Engineering. *TorchRec: A new high-performance library for building state-of-the-art recommendation systems.* [Blog](https://engineering.fb.com/2022/04/08/ai-research/torchrec/)
- Mudigere, Hao, Huang, Jia, Tulloch, Sridharan, Liu, Ozdal, Nie, Park, Luo, Yang, Gao, Ivchenko, Basant, Hu, Yang, Ardestani, Wang, Komuravelli, Chu, Yilmaz, Li, Krishnamoorthi, Chen, Smelyanskiy. *Software-Hardware Co-design for Fast and Scalable Training of Deep Learning Recommendation Models.* arXiv:2104.05158, 2021. [arXiv](https://arxiv.org/abs/2104.05158)
- NVIDIA NCCL. *Communication library for distributed GPU training.* [Docs](https://developer.nvidia.com/nccl)

## Collisionless embeddings — Monolith and HugeCTR HPS (chapter 10)

- Liu, Rangadurai, He, Malreddy, Gao, Liu, Chen, Lakshminarayanan, Mhaskar, Guo, Alam, Nagaraju, Pandey. *Monolith: Real Time Recommendation System With Collisionless Embedding Table.* arXiv:2209.07663 / DLRS 2022. [arXiv](https://arxiv.org/abs/2209.07663)
- Pagh, Rodler. *Cuckoo Hashing.* Journal of Algorithms 2004. [DOI](https://doi.org/10.1016/j.jalgor.2003.12.002) · [PDF](https://www.itu.dk/people/pagh/papers/cuckoo-jour.pdf)
- NVIDIA HugeCTR. *A deep neural network training framework designed for recommender systems.* [Repo](https://github.com/NVIDIA-Merlin/HugeCTR) · [Docs](https://nvidia-merlin.github.io/HugeCTR/main/)
- NVIDIA HugeCTR Hierarchical Parameter Server. *Documentation.* [Docs](https://nvidia-merlin.github.io/HugeCTR/main/hierarchical_parameter_server/index.html)
- NVIDIA Merlin. *Open-source framework for recsys.* [Repo](https://github.com/NVIDIA-Merlin)
- TensorFlow Recommenders Addons. *Dynamic embedding variant.* [Repo](https://github.com/tensorflow/recommenders-addons)

## Patterns from public tech-blog rankers (chapter 11)

- Haldar, Abdool, Ramanathan, Xu, Yang, Duan, Zhang, Fang, Wang, Xu, Davidson, Liu, Zhao, Yang, Ye, Lan, Chao, Han, Tsai, Thommes, Yi, Legrand. *Applying Deep Learning To Airbnb Search.* KDD 2019. [arXiv](https://arxiv.org/abs/1810.09591)
- Grbovic, Cheng. *Real-time Personalization using Embeddings for Search Ranking at Airbnb.* KDD 2018. [DOI](https://doi.org/10.1145/3219819.3219885) · [PDF](https://astro.temple.edu/~tua95067/kdd2018.pdf)
- Airbnb Engineering. *Blog.* [Medium](https://medium.com/airbnb-engineering)
- DoorDash Engineering. *Blog.* [Blog](https://doordash.engineering/)
- Instacart Engineering (tech.instacart.com). *Blog.* [Site](https://tech.instacart.com/)
- LinkedIn Engineering. *Blog.* [Blog](https://engineering.linkedin.com/blog)
- Spotify Engineering. *Blog.* [Blog](https://engineering.atspotify.com/)
- Spotify Research. [Site](https://research.atspotify.com/)
- TikTok / ByteDance — the Monolith paper above is the public record of TikTok's training infra; separate production deep-ranker papers from ByteDance appear across SIGIR / WWW / RecSys.

## Boundaries — training-pipeline-engineer and ai-infra-performance (chapter 12)

- *This chapter is a design / policy document and does not add primary research citations.* It references:
  - TorchRec and FBGEMM-GPU (above) for the ai-infra-performance peer's open-source surface.
  - PyTorch Distributed / TorchElastic (now `torchrun`) for the training-pipeline-engineer peer's platform scope. [Docs](https://pytorch.org/docs/stable/distributed.html) · [Elastic Docs](https://pytorch.org/docs/stable/elastic/run.html)
  - Kubeflow Training Operator. [Repo](https://github.com/kubeflow/training-operator)
  - Ray Train. [Docs](https://docs.ray.io/en/latest/train/train.html)
  - NVIDIA Nsight Systems / Nsight Compute profilers. [Nsight Systems](https://developer.nvidia.com/nsight-systems) · [Nsight Compute](https://developer.nvidia.com/nsight-compute)

## Datasets

- Criteo Labs. *Criteo 1TB Click Logs.* [Site](https://ailab.criteo.com/ressources/)
- Criteo Labs. *Kaggle Display Advertising Challenge.* [Site](https://www.kaggle.com/c/criteo-display-ad-challenge)
- Criteo Labs. *Criteo Attribution Modeling for Bidding dataset.* [Site](https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/)
- AliCCP (Ali-CCP). [Site](https://tianchi.aliyun.com/dataset/408)
- Avazu Click-Through Rate Prediction (Kaggle). [Site](https://www.kaggle.com/c/avazu-ctr-prediction)
- Taobao `user_behavior` benchmark. [Site](https://tianchi.aliyun.com/dataset/)
- KuaiRand. *A multi-task public dataset from Kuaishou.* [Site](https://kuairand.com/)
- MovieLens-25M. [Site](https://grouplens.org/datasets/movielens/25m/)

## Industry engineering posts (context)

- Meta Engineering. *DLRM, TorchRec, FBGEMM, Monolith comparators.* [Blog](https://engineering.fb.com/)
- Google Research. *Wide & Deep, MMoE, DCN, DCN v2, YouTube rankers.* [Blog](https://research.google/blog/)
- NVIDIA Merlin. *HugeCTR, HPS, Merlin frameworks.* [Blog](https://developer.nvidia.com/blog/tag/merlin/)
- Pinterest Engineering. *Ranker-shaped case studies.* [Medium](https://medium.com/pinterest-engineering)
- Alibaba Tech / Tianchi. *Ad ranking case studies.* [Alibaba Tech](https://alibabatech.medium.com/)
- Netflix Technology Blog. [Medium](https://netflixtechblog.com/)
