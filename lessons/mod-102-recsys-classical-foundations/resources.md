# Resources for mod-102-recsys-classical-foundations

These are the primary references the lecture chapters cite. Links point to the original paper, book, or engineering-blog source wherever possible.

## Neighborhood CF (chapter 01)

- Resnick, Iacovou, Suchak, Bergstrom, Riedl. *GroupLens: An Open Architecture for Collaborative Filtering of Netnews.* CSCW 1994. [DOI](https://doi.org/10.1145/192844.192905)
- Sarwar, Karypis, Konstan, Riedl. *Item-Based Collaborative Filtering Recommendation Algorithms.* WWW 2001. [PDF](https://files.grouplens.org/papers/www10_sarwar.pdf)
- Linden, Smith, York. *Amazon.com Recommendations: Item-to-Item Collaborative Filtering.* IEEE Internet Computing, 2003. [IEEE](https://ieeexplore.ieee.org/document/1167344)
- Herlocker, Konstan, Borchers, Riedl. *An Algorithmic Framework for Performing Collaborative Filtering.* SIGIR 1999. [DOI](https://doi.org/10.1145/312624.312682)
- Broder. *On the Resemblance and Containment of Documents.* SEQUENCES 1997. [IEEE](https://ieeexplore.ieee.org/document/666900)
- Charikar. *Similarity Estimation Techniques from Rounding Algorithms.* STOC 2002. [DOI](https://doi.org/10.1145/509907.509965)

## Matrix factorization — explicit feedback (chapter 02)

- Koren, Bell, Volinsky. *Matrix Factorization Techniques for Recommender Systems.* IEEE Computer, 2009. [IEEE](https://ieeexplore.ieee.org/document/5197422)
- Funk. *Netflix Update: Try This at Home.* Blog, 2006. [Archive](https://sifter.org/~simon/journal/20061211.html)
- Salakhutdinov, Mnih. *Probabilistic Matrix Factorization.* NeurIPS 2007. [PDF](https://papers.nips.cc/paper_files/paper/2007/file/d7322ed717dedf1eb4e6e52a37ea7bcd-Paper.pdf)
- Salakhutdinov, Mnih. *Bayesian Probabilistic Matrix Factorization using MCMC.* ICML 2008. [PDF](https://www.cs.toronto.edu/~rsalakhu/papers/bpmf.pdf)
- Koren. *Factorization Meets the Neighborhood: a Multifaceted Collaborative Filtering Model.* KDD 2008. [DOI](https://doi.org/10.1145/1401890.1401944)
- Koren. *Collaborative Filtering with Temporal Dynamics.* KDD 2009. [DOI](https://doi.org/10.1145/1557019.1557072)
- Johnson. *Logistic Matrix Factorization for Implicit Feedback Data.* NIPS 2014 Workshop on Distributed ML and Matrix Computations. [PDF](https://web.stanford.edu/~rezab/nips2014workshop/submits/logmat.pdf)
- Surprise library. [Site](https://surpriselib.com/) · [Repo](https://github.com/NicolasHug/Surprise)
- Cornac. *A Comparative Framework for Multimodal Recommender Systems* (Salah, Truong, Lauw). JMLR 2020. [Paper](https://www.jmlr.org/papers/v21/19-805.html) · [Docs](https://cornac.readthedocs.io/)
- Apache Spark MLlib. *Collaborative Filtering.* [Docs](https://spark.apache.org/docs/latest/ml-collaborative-filtering.html)
- Meng et al. *MLlib: Machine Learning in Apache Spark.* JMLR 2016. [Paper](https://www.jmlr.org/papers/v17/15-237.html)

## Implicit feedback and ALS (chapter 03)

- Hu, Koren, Volinsky. *Collaborative Filtering for Implicit Feedback Datasets.* ICDM 2008. [PDF](https://yifanhu.net/PUB/cf.pdf)
- Zhou, Wilkinson, Schreiber, Pan. *Large-scale Parallel Collaborative Filtering for the Netflix Prize.* AAIM 2008. [PDF](https://www.hpl.hp.com/personal/Robert_Schreiber/papers/2008%20AAIM%20Netflix/netflix_aaim08(submitted).pdf)
- Frederickson. `implicit` library. [Repo](https://github.com/benfred/implicit)
- Krichene, Rendle. *On Sampled Metrics for Item Recommendation.* KDD 2020 Best Paper. [DOI](https://doi.org/10.1145/3394486.3403226)

## BPR and pairwise ranking (chapter 04)

- Rendle, Freudenthaler, Gantner, Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009. [arXiv](https://arxiv.org/abs/1205.2618)
- Rendle, Freudenthaler. *Improving Pairwise Learning for Item Recommendation from Implicit Feedback.* WSDM 2014. [DOI](https://doi.org/10.1145/2556195.2556248)
- Weston, Bengio, Usunier. *WSABIE: Scaling Up to Large Vocabulary Image Annotation.* IJCAI 2011. [PDF](https://www.ijcai.org/Proceedings/11/Papers/460.pdf)
- Ning, Karypis. *SLIM: Sparse Linear Methods for Top-N Recommender Systems.* ICDM 2011. [IEEE](https://ieeexplore.ieee.org/document/6137254)

## Factorization Machines (chapter 05)

- Rendle. *Factorization Machines.* ICDM 2010. [PDF](https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf)
- Rendle. *Factorization Machines with libFM.* ACM TIST 2012. [DOI](https://doi.org/10.1145/2168752.2168771)
- Juan, Zhuang, Chin, Lin. *Field-aware Factorization Machines for CTR Prediction.* RecSys 2016. [DOI](https://doi.org/10.1145/2959100.2959134)
- libFM. [Repo](https://github.com/srendle/libfm) · [Site](http://www.libfm.org/)
- xLearn. [Repo](https://github.com/aksnzhy/xlearn)
- pytorch-fm (reference implementations of FM / FFM / DeepFM / xDeepFM / DCN / AutoInt / DLRM). [Repo](https://github.com/rixwew/pytorch-fm)
- Cheng et al. *Wide & Deep Learning for Recommender Systems.* DLRS 2016. [arXiv](https://arxiv.org/abs/1606.07792)
- Guo, Tang, Ye, Li, He. *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction.* IJCAI 2017. [arXiv](https://arxiv.org/abs/1703.04247)
- Lian, Zhou, Zhang, Chen, Xie, Sun. *xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems.* KDD 2018. [arXiv](https://arxiv.org/abs/1803.05170)
- Song et al. *AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks.* CIKM 2019. [arXiv](https://arxiv.org/abs/1810.11921)
- Wang et al. *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems.* WWW 2021. [arXiv](https://arxiv.org/abs/2008.13535)
- Naumov et al. *Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM).* arXiv 2019. [arXiv](https://arxiv.org/abs/1906.00091) · [Repo](https://github.com/facebookresearch/dlrm)
- Liu et al. *Monolith: Real Time Recommendation System With Collisionless Embedding Table.* arXiv 2022. [arXiv](https://arxiv.org/abs/2209.07663)

## Neural CF and reproducibility (chapter 06)

- He, Liao, Zhang, Nie, Hu, Chua. *Neural Collaborative Filtering.* WWW 2017. [arXiv](https://arxiv.org/abs/1708.05031)
- Dacrema, Cremonesi, Jannach. *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys 2019 Best Paper. [arXiv](https://arxiv.org/abs/1907.06902)
- Dacrema, Boglio, Cremonesi, Jannach. *A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research.* ACM TOIS 2021. [arXiv](https://arxiv.org/abs/1911.07698)
- Rendle, Krichene, Zhang, Anderson. *Neural Collaborative Filtering vs. Matrix Factorization Revisited.* RecSys 2020. [arXiv](https://arxiv.org/abs/2005.09683)
- Ferrari Dacrema's reproducibility repo. [Repo](https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation)

## LightFM and hybrid models (chapter 07)

- Kula. *Metadata Embeddings for User and Item Cold-start Recommendations.* CBRecSys 2015. [arXiv](https://arxiv.org/abs/1507.08439)
- LightFM. [Docs](https://making.lyst.com/lightfm/docs/home.html) · [Repo](https://github.com/lyst/lightfm)
- Weston, Bengio, Usunier. *WSABIE: Scaling Up to Large Vocabulary Image Annotation.* IJCAI 2011. [PDF](https://www.ijcai.org/Proceedings/11/Papers/460.pdf)
- Burke. *Hybrid Recommender Systems: Survey and Experiments.* User Modeling and User-Adapted Interaction, 2002. [Springer](https://link.springer.com/article/10.1023/A:1021240730564)

## Benchmarking and sampled-metrics critique (chapter 08)

- Zhao et al. *RecBole: Towards a Unified, Comprehensive and Efficient Framework for Recommendation Algorithms.* CIKM 2021. [arXiv](https://arxiv.org/abs/2011.01731) · [Repo](https://github.com/RUCAIBox/RecBole) · [Site](https://recbole.io/)
- Xu et al. *RecBole 2.0: Towards a More Up-to-Date Recommendation Library.* CIKM 2022. [arXiv](https://arxiv.org/abs/2206.07351)
- Salah, Truong, Lauw. *Cornac: A Comparative Framework for Multimodal Recommender Systems.* JMLR 2020. [Paper](https://www.jmlr.org/papers/v21/19-805.html) · [Docs](https://cornac.readthedocs.io/)
- Krichene, Rendle. *On Sampled Metrics for Item Recommendation.* KDD 2020 Best Paper. [DOI](https://doi.org/10.1145/3394486.3403226) · [arXiv](https://arxiv.org/abs/2010.15794)
- Said, Bellogín. *Comparative Recommender System Evaluation: Benchmarking Recommendation Frameworks.* RecSys 2014. [DOI](https://doi.org/10.1145/2645710.2645746)

## Datasets

- GroupLens. *MovieLens-25M dataset.* [Site](https://grouplens.org/datasets/movielens/25m/)
- Harper, Konstan. *The MovieLens Datasets: History and Context.* ACM TiiS 2015. [DOI](https://doi.org/10.1145/2827872)
- Hou et al. *Bridging Language and Items for Retrieval and Recommendation* (Amazon Reviews 2023). arXiv 2024. [arXiv](https://arxiv.org/abs/2403.03952) · [Dataset](https://amazon-reviews-2023.github.io/)
- Yelp. *Yelp Open Dataset.* [Site](https://www.yelp.com/dataset)

## Books and survey references

- Aggarwal. *Recommender Systems: The Textbook.* Springer, 2016. [Publisher](https://link.springer.com/book/10.1007/978-3-319-29659-3)
- Ricci, Rokach, Shapira (eds.). *Recommender Systems Handbook*, 3rd ed. Springer, 2022. [Publisher](https://link.springer.com/book/10.1007/978-1-0716-2197-4)
- Jannach, Zanker, Felfernig, Friedrich. *Recommender Systems: An Introduction.* Cambridge, 2010. [Publisher](https://www.cambridge.org/core/books/recommender-systems/0DB2D05C3C7CF77AC0E97EA55DFF4A4E)
- Zhang, Yao, Sun, Tay. *Deep Learning Based Recommender System: A Survey and New Perspectives.* ACM Computing Surveys 2019. [arXiv](https://arxiv.org/abs/1707.07435)
- Chen et al. *Bias and Debias in Recommender System: A Survey and Future Directions.* ACM TOIS 2022. [arXiv](https://arxiv.org/abs/2010.03240)

## Industry references (context for the module)

- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016. [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- Yi et al. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys 2019. [DOI](https://doi.org/10.1145/3298689.3346996)
- Gomez-Uribe, Hunt. *The Netflix Recommender System.* ACM TMIS 2015. [DOI](https://dl.acm.org/doi/10.1145/2843948)
