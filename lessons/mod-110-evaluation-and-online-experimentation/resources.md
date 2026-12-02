# Resources for mod-110-evaluation-and-online-experimentation

Primary references cited by the chapters. Links go to the original paper, book, library documentation, or engineering-blog source wherever possible.

## The offline metric slate (chapter 01)

- Järvelin, Kekäläinen. *IR Evaluation Methods for Retrieving Highly Relevant Documents (NDCG).* SIGIR 2000. [paper](https://dl.acm.org/doi/10.1145/345508.345545)
- Järvelin, Kekäläinen. *Cumulated Gain-Based Evaluation of IR Techniques.* ACM TOIS 2002. [paper](https://dl.acm.org/doi/10.1145/582415.582418)
- Chapelle, Metlzer, Zhang, Grinspan. *Expected Reciprocal Rank for Graded Relevance (ERR).* CIKM 2009. [paper](https://dl.acm.org/doi/10.1145/1645953.1646033)
- Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* J. of the American Statistical Association, 1927. [paper](https://www.jstor.org/stable/2276774) (the Wilson score interval)
- Agresti, Coull. *Approximate is Better than "Exact" for Interval Estimation of Binomial Proportions.* The American Statistician, 1998. [paper](https://www.jstor.org/stable/2685469) (follow-up comparing Wilson, Clopper-Pearson, Agresti-Coull)
- Efron, Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall / CRC, 1994. [book](https://www.routledge.com/An-Introduction-to-the-Bootstrap/Efron-Tibshirani/p/book/9780412042317)
- Clopper, Pearson. *The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial.* Biometrika, 1934. [paper](https://academic.oup.com/biomet/article-abstract/26/4/404/291538)

## Sampled metrics and the Krichene-Rendle critique (chapter 02)

- Krichene, Rendle. *On Sampled Metrics for Item Recommendation.* KDD 2020 Best Paper. [arXiv](https://arxiv.org/abs/2003.11929) · [ACM](https://dl.acm.org/doi/10.1145/3394486.3403226)
- Rendle, Krichene, Zhang, Anderson. *Revisiting the Performance of iALS on Item Recommendation Benchmarks.* RecSys 2022. [arXiv](https://arxiv.org/abs/2110.14037) (Rendle-group follow-up on evaluation discipline)
- Cañamares, Castells. *Should I Follow the Crowd? A Probabilistic Analysis of the Effectiveness of Popularity in Recommender Systems.* SIGIR 2018. [paper](https://dl.acm.org/doi/10.1145/3209978.3210014) (related prior work on popularity-biased evaluation)
- He, Liao, Zhang, Nie, Hu, Chua. *Neural Collaborative Filtering (NeuMF).* WWW 2017. [arXiv](https://arxiv.org/abs/1708.05031) (origin of the "1 pos + 99 neg" protocol)

## Dacrema reproducibility standard (chapter 03)

- Ferrari Dacrema, Cremonesi, Jannach. *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys 2019 Best Paper. [arXiv](https://arxiv.org/abs/1907.06902) · [ACM](https://dl.acm.org/doi/10.1145/3298689.3347058)
- Ferrari Dacrema, Boglio, Cremonesi, Jannach. *A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research.* ACM TOIS 2021 (extended version). [paper](https://dl.acm.org/doi/10.1145/3434185)
- Liang, Krishnan, Hoffman, Jebara. *Variational Autoencoders for Collaborative Filtering (Mult-VAE).* WWW 2018. [arXiv](https://arxiv.org/abs/1802.05814) (a neural model that survives the critique)
- Rendle, Zhang, Koren. *On the Difficulty of Evaluating Baselines: A Study on Recommender Systems.* 2019. [arXiv](https://arxiv.org/abs/1905.01395) (sister critique: baselines are routinely under-tuned)
- Sun, Yang, Meng, Liu, Zheng, Hu, Wan. *Are We Evaluating Rigorously? Benchmarking Recommendation for Reproducible Evaluation and Fair Comparison.* RecSys 2020. [paper](https://dl.acm.org/doi/10.1145/3383313.3412489)

## Benchmarking frameworks (chapter 04)

- Zhao, Mu, Hou, Lin, Chen, Pan, Li, Lu, Wang, Tian, Min, Feng, Fan, Chen, Wang, Ji, Li, Wang. *RecBole: Towards a Unified, Comprehensive and Efficient Framework for Recommendation Algorithms.* CIKM 2021. [arXiv](https://arxiv.org/abs/2011.01731) · [Repo](https://github.com/RUCAIBox/RecBole) · [Docs](https://recbole.io/)
- Zhao, Chen, Xu, Mu, Hou, Chen, Li, Wang, Zhao, Yan, Hu, Pan, Min, Wu, Chen, Tao, Lin, Wang, Ji, Wen. *RecBole 2.0: Towards a More Up-to-Date Recommendation Library.* CIKM 2022. [arXiv](https://arxiv.org/abs/2206.07351) (v2 release reference)
- Salah, Truong, Lauw. *Cornac: A Comparative Framework for Multimodal Recommender Systems.* JMLR 2020. [paper](https://jmlr.org/papers/v21/19-805.html) · [Repo](https://github.com/PreferredAI/cornac) · [Site](https://cornac.preferred.ai/)
- Anelli, Bellogín, Ferrara, Malitesta, Merra, Pomo, Donini, Di Noia. *Elliot: A Comprehensive and Rigorous Framework for Reproducible Recommender Systems Evaluation.* SIGIR 2021. [arXiv](https://arxiv.org/abs/2103.02590) · [Repo](https://github.com/sisinflab/elliot)
- Beel, Breitinger, Langer, Lommatzsch, Gipp. *Towards Reproducibility in Recommender-Systems Research.* User Modeling and User-Adapted Interaction 2016. [paper](https://link.springer.com/article/10.1007/s11257-016-9174-x)
- Open Bandit Pipeline (OBP) — Saito, Aihara, Matsutani, Narita. *Open Bandit Dataset and Pipeline.* NeurIPS 2021 Datasets. [arXiv](https://arxiv.org/abs/2008.07146) · [Repo](https://github.com/st-tech/zr-obp) (relevant for OPE-side of the launch gate; see mod-107 ch. 08 – 10)

## Trustworthy A/B experiments (chapter 05)

- Kohavi, Tang, Xu. *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing.* Cambridge University Press, 2020. [book](https://experimentguide.com/)
- Kohavi, Deng, Longbotham, Xu. *Seven Rules of Thumb for Web Site Experimenters.* KDD 2014. [paper](https://www.exp-platform.com/Documents/2014%20experimentersRulesOfThumb.pdf)
- Kohavi, Longbotham, Sommerfield, Henne. *Controlled Experiments on the Web: Survey and Practical Guide.* Data Mining and Knowledge Discovery, 2009. [paper](https://www.exp-platform.com/Documents/controlledExperimentDMKD.pdf)
- Fabijan, Gupchup, Gupta, Omhover, Qin, Vermeer, Dmitriev. *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners.* KDD 2019. [paper](https://www.microsoft.com/en-us/research/publication/diagnosing-sample-ratio-mismatch-in-online-controlled-experiments-a-taxonomy-and-rules-of-thumb-for-practitioners/)
- Deng, Shi. *Data-Driven Metric Development for Online Controlled Experiments: Seven Lessons Learned.* KDD 2016. [paper](https://www.exp-platform.com/Documents/2016KDD-OEC.pdf)
- Dmitriev, Gupta, Kim, Vaz. *A Dirty Dozen: Twelve Common Metric Interpretation Pitfalls in Online Controlled Experiments.* KDD 2017. [paper](https://www.exp-platform.com/Documents/2017%20-%20DirtyDozen.pdf)
- Johari, Pekelis, Walsh. *Always Valid Inference: Bringing Sequential Analysis to A/B Testing.* KDD 2017. [arXiv](https://arxiv.org/abs/1512.04922) (the mSPRT-flavoured always-valid approach)
- Howard, Ramdas, McAuliffe, Sekhon. *Time-Uniform, Nonparametric, Nonasymptotic Confidence Sequences.* Annals of Statistics, 2021. [arXiv](https://arxiv.org/abs/1810.08240) (modern anytime-valid foundation)
- Ramdas, Grünwald, Vovk, Shafer. *Game-Theoretic Statistics and Safe Anytime-Valid Inference.* Statistical Science, 2023. [arXiv](https://arxiv.org/abs/2210.01948) (e-values and e-processes overview)
- Pocock. *Group Sequential Methods in the Design and Analysis of Clinical Trials.* Biometrika, 1977. [paper](https://www.jstor.org/stable/2335684)
- O'Brien, Fleming. *A Multiple Testing Procedure for Clinical Trials.* Biometrics, 1979. [paper](https://www.jstor.org/stable/2530245)
- Microsoft Experimentation Platform. [Site](https://exp-platform.com/) (public collection of the Kohavi-Tang-Xu lineage's writing)

## CUPED and interleaving (chapter 06)

- Deng, Xu, Kohavi, Walker. *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED).* WSDM 2013. [paper](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)
- Xie, Aurisset. *Improving the Sensitivity of Online Controlled Experiments: Case Studies at Netflix.* KDD 2016. [arXiv](https://arxiv.org/abs/1603.05067) (Netflix application of CUPED)
- Poyarkov, Drutsa, Khalyavin, Gusev, Serdyukov. *Boosted Decision Tree Regression Adjustment for Variance Reduction in Online Controlled Experiments.* KDD 2016. [paper](https://dl.acm.org/doi/10.1145/2939672.2939688) (CUPED-ML variants)
- Joachims. *Evaluating Retrieval Performance Using Clickthrough Data.* SIGIR 2003 / Text Mining 2003. [paper](https://www.cs.cornell.edu/people/tj/publications/joachims_02c.pdf) (interleaving origin)
- Radlinski, Kurup, Joachims. *How Does Clickthrough Data Reflect Retrieval Quality? (Team-Draft Interleaving).* CIKM 2008. [paper](https://www.cs.cornell.edu/people/tj/publications/radlinski_etal_08b.pdf)
- Chapelle, Joachims, Radlinski, Yue. *Large-Scale Validation and Analysis of Interleaved Search Evaluation.* ACM TOIS 2012. [paper](https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf)
- Hofmann, Whiteson, de Rijke. *A Probabilistic Method for Inferring Preferences from Clicks (Probabilistic Interleaving).* CIKM 2011. [paper](https://dl.acm.org/doi/10.1145/2063576.2063618)
- Radlinski, Craswell. *Optimized Interleaving for Online Retrieval Evaluation.* WSDM 2013. [paper](https://dl.acm.org/doi/10.1145/2433396.2433429)
- Netflix Technology Blog. *Innovating Faster on Personalization Algorithms at Netflix Using Interleaving.* 2017. [Medium](https://netflixtechblog.com/interleaving-in-online-experiments-at-netflix-a04ee392ec55)

## Network spillover and marketplace experiments (chapter 07)

- Holtz, Lobel, Liskovich, Aral. *Reducing Interference Bias in Online Marketplace Experiments Using Cluster Randomized Trials: Evidence from a Pricing Meta-Experiment on Airbnb.* KDD 2020. [arXiv](https://arxiv.org/abs/2004.12162)
- Ugander, Karrer, Backstrom, Kleinberg. *Graph Cluster Randomization: Network Exposure to Multiple Universes.* KDD 2013. [paper](https://cs.stanford.edu/people/jugander/papers/kdd13-exposureDesigns.pdf)
- Eckles, Karrer, Ugander. *Design and Analysis of Experiments in Networks: Reducing Bias from Interference.* Journal of Causal Inference, 2017. [arXiv](https://arxiv.org/abs/1404.7530)
- Bakshy, Eckles, Yan, Rosenn. *Social Influence in Social Advertising: Evidence from Field Experiments.* EC 2012. [paper](https://arxiv.org/abs/1206.4327)
- Chamandy. *Experimentation in a Ridesharing Marketplace.* Lyft Engineering, 2016. [blog](https://eng.lyft.com/experimentation-in-a-ridesharing-marketplace-b39db027a66e)
- DoorDash Data Science team. *Switchback Tests and Randomized Experimentation Under Network Effects at DoorDash.* DoorDash Engineering, 2018 – 2022 (multiple posts). [blog](https://doordash.engineering/)
- Bojinov, Simchi-Levi, Zhao. *Design and Analysis of Switchback Experiments.* Management Science, 2023. [arXiv](https://arxiv.org/abs/2009.00148) (formal switchback analysis)
- Hudgens, Halloran. *Toward Causal Inference with Interference.* JASA, 2008. [paper](https://www.tandfonline.com/doi/abs/10.1198/016214508000000292) (foundational interference paper)
- Aronow, Samii. *Estimating Average Causal Effects Under General Interference.* Annals of Applied Statistics, 2017. [arXiv](https://arxiv.org/abs/1305.6156)
- Johari, Weintraub, Van Roy. *Experimental Design in Two-Sided Platforms: An Analysis of Bias.* Management Science, 2022. [arXiv](https://arxiv.org/abs/2002.05670)
- Farias, Li, Peng, Zheng. *Markovian Interference in Experiments.* NeurIPS 2022. [arXiv](https://arxiv.org/abs/2206.02371)
- Instacart Engineering, Uber Engineering, Airbnb Engineering, Lyft Engineering — ongoing engineering-blog literature on marketplace experimentation. (See each company's engineering blog for latest posts.)

## Authoring the online experimentation standard (chapter 08)

- *This chapter is a composition / standards-authoring document. It does not introduce new primary references beyond chapters 05 – 07 and mod-107 chapter 10.*
- Kohavi, Tang, Xu (above) — the *Trustworthy Online Controlled Experiments* book is the single best reference for the scope and sections of an org-level standard.
- Xu, Chen, Kazemi, Alipourfard, Tang. *From Infrastructure to Culture: A/B Testing Challenges in Large Scale Social Networks.* KDD 2015. [paper](https://www.kdd.org/kdd2015/papers.html) (LinkedIn's experimentation discipline write-up)
- Deng, Hu. *Diluted Treatment Effect Estimation for Trigger Analysis in Online Controlled Experiments.* WSDM 2015. [paper](https://www.exp-platform.com/Documents/2015%20WSDM-DilutedTreatment.pdf) (trigger analysis — a standard section in a mature standard)
- Dmitriev, Wu. *Measuring Metrics.* CIKM 2016. [paper](https://www.exp-platform.com/Documents/2016%20CIKM-%20MeasuringMetrics.pdf)

## Boundaries to peer evaluation tracks (chapter 09)

- *This chapter is a scope / boundary document.* Primary references for the peer-track depths it names:
- Imbens, Rubin. *Causal Inference for Statistics, Social, and Biomedical Sciences.* Cambridge, 2015. [book](https://www.cambridge.org/core/books/causal-inference-for-statistics-social-and-biomedical-sciences/71126BE90C58F1A431FE9B2DD07938AB) (the canonical causal-inference reference for the peer `model-evaluation-engineer-learning` track)
- Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, Robins. *Double/Debiased Machine Learning for Treatment and Structural Parameters.* ECTA 2018. [arXiv](https://arxiv.org/abs/1608.00060)
- Hahn. *On the Role of the Propensity Score in Efficient Semiparametric Estimation of Average Treatment Effects.* Econometrica, 1998. [paper](https://www.jstor.org/stable/2998560)
- Van der Vaart. *Asymptotic Statistics.* Cambridge, 2000. [book](https://www.cambridge.org/core/books/asymptotic-statistics/A3C7DAD3F7E66A1FA60E9C8FE132EE1D)
- Pearl. *Causality: Models, Reasoning, and Inference.* Cambridge, 2nd ed. 2009. [book](https://www.cambridge.org/core/books/causality/B0046844FAE10CBF274D4ACBDAEB5F5B)
- Wager, Athey. *Estimation and Inference of Heterogeneous Treatment Effects using Random Forests.* JASA, 2018. [arXiv](https://arxiv.org/abs/1510.04342) (causal forests — HTE)
- Künzel, Sekhon, Bickel, Yu. *Metalearners for Estimating Heterogeneous Treatment Effects Using Machine Learning.* PNAS 2019. [arXiv](https://arxiv.org/abs/1706.03461)
- EconML (Microsoft Research). [Repo](https://github.com/py-why/EconML) (library of methodology-of-methodology estimators)
- DoWhy. [Repo](https://github.com/py-why/dowhy)
- Es, James, Epsinoza, Schmid, Luc. *Ragas: Automated Evaluation of Retrieval-Augmented Generation.* arXiv 2023. [arXiv](https://arxiv.org/abs/2309.15217) (ai-eval-engineer-learning reference for RAG eval)
- Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023. [arXiv](https://arxiv.org/abs/2306.05685) (LLM-as-judge methodology)

## Datasets

- MovieLens-1M and MovieLens-20M. [Site](https://grouplens.org/datasets/movielens/)
- Amazon Product Reviews (McAuley group). [Site](https://nijianmo.github.io/amazon/index.html)
- Pinterest-20 (He et al. NeuMF). [Site](https://sites.google.com/site/xueatalphabeta/academic-projects)
- Yelp Open Dataset. [Site](https://www.yelp.com/dataset)
- Gowalla / Foursquare. [Site](https://snap.stanford.edu/data/loc-gowalla.html)
- LastFM-1K / LastFM-1B. [Site](http://ocelma.net/MusicRecommendationDataset/)
- Steam Reviews. [Site](https://cseweb.ucsd.edu/~jmcauley/datasets.html)
- MIND (Microsoft News). [Site](https://msnews.github.io/)
- Yahoo! R3 Music Ratings (MCAR test slice). [Site](https://webscope.sandbox.yahoo.com/)
- KuaiRec, KuaiRand (Kuaishou). [KuaiRec](https://kuairec.com/) · [KuaiRand](https://kuairand.com/)
- Open Bandit Dataset (ZOZOTOWN, with real logging-policy probabilities). [Site](https://research.zozo.com/data.html)

## Libraries and tooling

- **RecBole.** [Repo](https://github.com/RUCAIBox/RecBole) · [Docs](https://recbole.io/)
- **Cornac.** [Repo](https://github.com/PreferredAI/cornac) · [Docs](https://cornac.preferred.ai/)
- **Elliot.** [Repo](https://github.com/sisinflab/elliot)
- **Open Bandit Pipeline.** [Repo](https://github.com/st-tech/zr-obp)
- **EconML** and **DoWhy** (Microsoft Research). Causal / treatment-effect estimation. [EconML](https://github.com/py-why/EconML) · [DoWhy](https://github.com/py-why/dowhy)
- **CausalML** (Uber). [Repo](https://github.com/uber/causalml) (HTE estimators)
- **statsmodels**. [Docs](https://www.statsmodels.org/) (power analysis, chi-square tests, standard statistical tests)
- **scipy.stats**. [Docs](https://docs.scipy.org/doc/scipy/reference/stats.html)
- **Optuna**, **Ray Tune**, **Ax** — hyperparameter sweep tooling for matched-budget evaluation.
- **pingouin** — convenient Python stats library for paired tests and effect-size estimators.

## Industry engineering posts (context)

- **Microsoft Experimentation Platform.** [Site](https://exp-platform.com/) (CUPED, SRM, many methodology papers)
- **Netflix Technology Blog.** [Medium](https://netflixtechblog.com/) (interleaving, variance reduction case studies)
- **Airbnb Engineering.** [Medium](https://medium.com/airbnb-engineering) (marketplace experimentation posts, cluster designs)
- **LinkedIn Engineering.** [Blog](https://engineering.linkedin.com/blog) (A/B testing at scale, HTE analysis)
- **DoorDash Engineering.** [Blog](https://doordash.engineering/) (switchback designs)
- **Lyft Engineering.** [Blog](https://eng.lyft.com/) (ridesharing marketplace experiments)
- **Uber Engineering.** [Blog](https://www.uber.com/blog/engineering/) (Morpheus / XP experimentation platform)
- **Instacart Engineering.** [Blog](https://tech.instacart.com/) (marketplace experimentation discipline)
- **Meta Engineering / Facebook Research.** [Site](https://research.facebook.com/) (graph-cluster designs, social-network experiments)
- **Pinterest Engineering.** [Medium](https://medium.com/pinterest-engineering) (CUPED and variance reduction case studies)
- **Yelp Engineering.** [Blog](https://engineeringblog.yelp.com/) (search ranking A/B practice)
- **Spotify Engineering.** [Blog](https://engineering.atspotify.com/) (experimentation at the content-recommendation scale)

## Classical statistical references

- Casella, Berger. *Statistical Inference.* Cengage / Duxbury, 2nd ed. 2001. [book](https://www.cengage.com/c/statistical-inference-2e-casella-berger/)
- Wasserman. *All of Statistics.* Springer, 2004. [book](https://link.springer.com/book/10.1007/978-0-387-21736-9)
- Hastie, Tibshirani, Friedman. *The Elements of Statistical Learning.* Springer, 2nd ed. 2009. [book](https://hastie.su.domains/ElemStatLearn/)
- Efron, Hastie. *Computer Age Statistical Inference.* Cambridge, 2016. [book](https://web.stanford.edu/~hastie/CASI/)
