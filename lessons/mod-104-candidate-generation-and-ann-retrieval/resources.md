# Resources for mod-104-candidate-generation-and-ann-retrieval

Primary references cited by the chapters. Links go to the original paper, book, tool documentation, or engineering-blog source wherever possible.

## The retrieval stage in the cascade (chapter 01)

- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016. [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- Huang, Sharma, Xu, Sundaralingam, Jiang, Liu, Wang, Shah. *Embedding-based Retrieval in Facebook Search.* KDD 2020. [arXiv](https://arxiv.org/abs/2006.11632)
- Ying, He, Chen, Eksombatchai, Hamilton, Leskovec. *Graph Convolutional Neural Networks for Web-Scale Recommender Systems (PinSage).* KDD 2018. [arXiv](https://arxiv.org/abs/1806.01973)
- Robertson, Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 2009. [DOI](https://doi.org/10.1561/1500000019)

## Two-tower retrieval and sampled softmax (chapter 02)

- Yi, Yang, Hong, Cheng, Heldt, Soumukkamol, Chen, Chi. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys 2019. [DOI](https://doi.org/10.1145/3298689.3346996) · [PDF](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/)
- Jean, Cho, Memisevic, Bengio. *On Using Very Large Target Vocabulary for Neural Machine Translation.* ACL 2015. [arXiv](https://arxiv.org/abs/1412.2007)
- Bengio, Senécal. *Adaptive Importance Sampling to Accelerate Training of a Neural Probabilistic Language Model.* IEEE Transactions on Neural Networks, 2008. [DOI](https://doi.org/10.1109/TNN.2007.912312)
- TensorFlow Recommenders (TFRS). *Documentation.* [Site](https://www.tensorflow.org/recommenders) · [Repo](https://github.com/tensorflow/recommenders)
- TorchRec. *PyTorch recommender library.* [Repo](https://github.com/pytorch/torchrec)

## Negatives strategy (chapter 03)

- Huang et al. *Embedding-based Retrieval in Facebook Search (EBR).* KDD 2020. [arXiv](https://arxiv.org/abs/2006.11632)
- Grbovic, Cheng. *Real-time Personalization using Embeddings for Search Ranking at Airbnb.* KDD 2018. [DOI](https://doi.org/10.1145/3219819.3219885) · [PDF](https://astro.temple.edu/~tua95067/kdd2018.pdf)
- Rendle, Freudenthaler, Gantner, Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009. [arXiv](https://arxiv.org/abs/1205.2618)
- Mikolov, Sutskever, Chen, Corrado, Dean. *Distributed Representations of Words and Phrases and their Compositionality.* NeurIPS 2013 (word2vec with negative sampling). [arXiv](https://arxiv.org/abs/1310.4546)
- Dacrema, Ferrari Dalla Negra, Jannach, Cremonesi. *A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research.* ACM TOIS 2021. [arXiv](https://arxiv.org/abs/1911.07698)

## ANN libraries and index families (chapter 04)

- Johnson, Douze, Jégou. *Billion-scale similarity search with GPUs.* IEEE Transactions on Big Data, 2019 (FAISS). [arXiv](https://arxiv.org/abs/1702.08734) · [Repo](https://github.com/facebookresearch/faiss) · [Wiki](https://github.com/facebookresearch/faiss/wiki)
- Guo, Sun, Lindgren, Geng, Simcha, Chern, Kumar. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization.* ICML 2020 (ScaNN). [arXiv](https://arxiv.org/abs/1908.10396) · [Repo](https://github.com/google-research/google-research/tree/master/scann)
- Malkov, Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 2018 (HNSW). [arXiv](https://arxiv.org/abs/1603.09320) · [hnswlib](https://github.com/nmslib/hnswlib)
- Jégou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* IEEE TPAMI 2011. [DOI](https://doi.org/10.1109/TPAMI.2010.57)
- Ge, He, Ke, Sun. *Optimized Product Quantization.* IEEE TPAMI 2014. [DOI](https://doi.org/10.1109/TPAMI.2013.240)
- Sivic, Zisserman. *Video Google: A Text Retrieval Approach to Object Matching in Videos.* ICCV 2003 (IVF origin). [PDF](https://www.robots.ox.ac.uk/~vgg/publications/papers/sivic03.pdf)
- Annoy. *Spotify open-source ANN library.* [Repo](https://github.com/spotify/annoy)
- Aumüller, Bernhardsson, Faithfull. *ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms.* Information Systems, 2020. [DOI](https://doi.org/10.1016/j.is.2019.02.006) · [Site](https://ann-benchmarks.com/)

## Operating ANN indices in production (chapter 05)

- FAISS documentation and wiki. *Index factory, GPU variants, index I/O.* [Wiki](https://github.com/facebookresearch/faiss/wiki)
- Pinecone Engineering, Weaviate Engineering, Qdrant Engineering — product-blog posts on vector DB serving patterns (freshness, replica topology, filter-first vs filter-last). *(Published content indexed by each company's engineering blog.)*
- Apache Iceberg. [Site](https://iceberg.apache.org/)
- Delta Lake. [Site](https://delta.io/)
- Apache Hudi. [Site](https://hudi.apache.org/)

## Graph-based retrieval (chapter 06)

- Ying et al. *PinSage* KDD 2018 (above).
- Hamilton, Ying, Leskovec. *Inductive Representation Learning on Large Graphs (GraphSAGE).* NeurIPS 2017. [arXiv](https://arxiv.org/abs/1706.02216)
- Kipf, Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017. [arXiv](https://arxiv.org/abs/1609.02907)
- Veličković, Cucurull, Casanova, Romero, Liò, Bengio. *Graph Attention Networks.* ICLR 2018. [arXiv](https://arxiv.org/abs/1710.10903)
- Eksombatchai, Jindal, Liu, Liu, Sharma, Sugnet, Ulrich, Leskovec. *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time.* WWW 2018. [arXiv](https://arxiv.org/abs/1711.07601)
- He, Deng, Wang, Li, Zhang, Wang. *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.* SIGIR 2020. [arXiv](https://arxiv.org/abs/2002.02126)
- PyTorch Geometric. [Site](https://pytorch-geometric.readthedocs.io/) · [Repo](https://github.com/pyg-team/pytorch_geometric)
- Deep Graph Library (DGL). [Site](https://www.dgl.ai/) · [Repo](https://github.com/dmlc/dgl)
- Dacrema, Cremonesi, Jannach. Reproducibility study (above) — covers graph-recsys baselines.

## Hybrid lexical + semantic retrieval (chapter 07)

- Cormack, Clarke, Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009. [DOI](https://doi.org/10.1145/1571941.1572114) · [PDF](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- Formal, Piwowarski, Clinchant. *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking.* SIGIR 2021. [arXiv](https://arxiv.org/abs/2107.05720)
- Mallia, Khattab, Suel, Tonellotto. *Learning Passage Impacts for Inverted Indexes (DeepImpact).* SIGIR 2021. [arXiv](https://arxiv.org/abs/2104.12016)
- Lin. *The Neural Hype and Comparisons Against Weak Baselines.* SIGIR Forum, 2019. [DOI](https://doi.org/10.1145/3458307.3458310)
- Carbonell, Goldstein. *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* SIGIR 1998. [DOI](https://doi.org/10.1145/290941.291025)
- Vespa. *Documentation, nearest-neighbour and BM25 ranking.* [Docs](https://docs.vespa.ai/) · [Repo](https://github.com/vespa-engine/vespa)
- Elasticsearch. *kNN search documentation.* [Docs](https://www.elastic.co/guide/en/elasticsearch/reference/current/knn-search.html)
- OpenSearch. *k-NN plugin documentation.* [Docs](https://opensearch.org/docs/latest/search-plugins/knn/)
- Qdrant. *Documentation.* [Site](https://qdrant.tech/documentation/) · [Repo](https://github.com/qdrant/qdrant)
- Milvus. *Documentation.* [Site](https://milvus.io/docs) · [Repo](https://github.com/milvus-io/milvus)
- Weaviate. *Documentation.* [Site](https://weaviate.io/developers/weaviate) · [Repo](https://github.com/weaviate/weaviate)
- Apache Lucene. [Site](https://lucene.apache.org/)

## Multi-interest and diversity-aware retrieval (chapter 08)

- Li, Liu, Lin, Zhang, Qin, Zhu, Xie, Zhang, Zhao, Yu. *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (MIND).* CIKM 2019. [arXiv](https://arxiv.org/abs/1904.08030)
- Cen, Zhang, Zou, Zhou, Yang, Tang. *Controllable Multi-Interest Framework for Recommendation (ComiRec).* KDD 2020. [arXiv](https://arxiv.org/abs/2005.09347)
- Sabour, Frosst, Hinton. *Dynamic Routing Between Capsules.* NeurIPS 2017. [arXiv](https://arxiv.org/abs/1710.09829)
- Kulesza, Taskar. *Determinantal Point Processes for Machine Learning.* Foundations and Trends in Machine Learning, 2012. [arXiv](https://arxiv.org/abs/1207.6083)
- Chen, Zhang, Zhou. *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity.* NeurIPS 2018. [arXiv](https://arxiv.org/abs/1709.05135)

## Authoring the retrieval-stack standard (chapter 09)

- *This chapter is a design / policy document.* It cites the paper + tooling references of the chapters it summarises — no new primary sources.

## Boundaries (chapter 10)

- RAG — Lewis, Perez, Piktus, Petroni, Karpukhin, Goyal, Küttler, Lewis, Yih, Rocktäschel, Riedel, Kiela. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. [arXiv](https://arxiv.org/abs/2005.11401)
- Dense Passage Retrieval — Karpukhin, Oğuz, Min, Lewis, Wu, Edunov, Chen, Yih. *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP 2020. [arXiv](https://arxiv.org/abs/2004.04906)
- Sentence-BERT — Reimers, Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019. [arXiv](https://arxiv.org/abs/1908.10084)
- Devlin, Chang, Lee, Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019. [arXiv](https://arxiv.org/abs/1810.04805)
- Sanh, Debut, Chaumond, Wolf. *DistilBERT, a distilled version of BERT.* NeurIPS 2019 Workshop. [arXiv](https://arxiv.org/abs/1910.01108)
- BEIR benchmark — Thakur, Reimers, Rücklé, Srivastava, Gurevych. *BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets. [arXiv](https://arxiv.org/abs/2104.08663)
- TREC — National Institute of Standards and Technology. *Text REtrieval Conference proceedings.* [Site](https://trec.nist.gov/)

## Datasets

- GroupLens. *MovieLens-25M.* [Site](https://grouplens.org/datasets/movielens/25m/)
- Harper, Konstan. *The MovieLens Datasets: History and Context.* ACM TiiS 2015. [DOI](https://doi.org/10.1145/2827872)
- Hou, Li, He, Zhang, Zhang, Li, Shao, Deng, McAuley. *Bridging Language and Items for Retrieval and Recommendation (Amazon Reviews 2023).* arXiv 2024. [arXiv](https://arxiv.org/abs/2403.03952) · [Dataset](https://amazon-reviews-2023.github.io/)
- Yelp Open Dataset. [Site](https://www.yelp.com/dataset)
- Taobao `ad display/click` and `user_behavior` benchmarks. [Site](https://tianchi.aliyun.com/dataset)
- MSMARCO. *Passage ranking benchmark.* [Site](https://microsoft.github.io/msmarco/)

## Industry engineering posts (context)

- Pinterest Engineering. *PinSage and successors.* [Medium](https://medium.com/pinterest-engineering)
- Meta Engineering. *EBR, FAISS, TorchRec.* [Blog](https://engineering.fb.com/)
- Netflix Technology Blog. [Medium](https://netflixtechblog.com/)
- Spotify Engineering. *Annoy, home-feed retrieval posts.* [Blog](https://engineering.atspotify.com/)
- Airbnb Engineering. *Listing-embeddings posts.* [Medium](https://medium.com/airbnb-engineering)
- Google Research. *ScaNN, two-tower, YouTube.* [Blog](https://research.google/blog/)
- Elastic Engineering. *kNN and hybrid-retrieval posts.* [Blog](https://www.elastic.co/blog/)
- Vespa Engineering. *Hybrid-ranking tutorials.* [Blog](https://blog.vespa.ai/)
